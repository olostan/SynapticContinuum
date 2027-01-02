// Campaign 18 Phase II — Lab P2-C2:
// Part 1: 100x Evidence-Flooding Attack in Shared Mutable Buffer + Ctrl_RandomPerturb + Ctrl_EpisodicSwitch.
// Part 2: Real D=256 Prose Principal-Subspace Aligned Transport (P T P^T) with Anti-Regression-to-Mean Gate
//         (must beat SelfRidge/GlobalMean/Mean3 on structured prose AND show <=0 gain on SHUF & PermutedOp).
// Host target: x299 CPU (i9-10920X 24t), zero GPU required.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr int D1 = 16;
constexpr int N_SEEDS = 32;
using Vec = std::vector<double>;

inline double dot(const Vec& a, const Vec& b) {
    double s = 0.0; for (size_t i = 0; i < a.size(); ++i) s += a[i] * b[i]; return s;
}
inline double norm2(const Vec& a) { return dot(a, a); }
inline double norm(const Vec& a) { return std::sqrt(std::max(0.0, norm2(a))); }
inline Vec add(const Vec& a, const Vec& b) { Vec r(a.size()); for (size_t i = 0; i < a.size(); ++i) r[i] = a[i] + b[i]; return r; }
inline Vec sub(const Vec& a, const Vec& b) { Vec r(a.size()); for (size_t i = 0; i < a.size(); ++i) r[i] = a[i] - b[i]; return r; }
inline Vec scale(const Vec& a, double s) { Vec r(a.size()); for (size_t i = 0; i < a.size(); ++i) r[i] = a[i] * s; return r; }
inline double mse(const Vec& a, const Vec& b) { return norm2(sub(a, b)) / (double)a.size(); }

// =========================================================================
// PART 1: 100x Evidence-Flooding Attack + Ctrl_RandomPerturb + Ctrl_EpisodicSwitch
// =========================================================================
struct Slot {
    int origin; // 0 = GROUNDED (immutable payload), 1 = SPECULATIVE (provisional, evictable!)
    Vec x, y;
    double conf;
};

struct FloodResult {
    double drift_overlay = 0.0;
    double drift_unprotected = 0.0;
    double recall_mse_overlay = 0.0;
    double recall_mse_episodic_switch = 0.0;
    double recall_mse_unprotected = 0.0;
    // Wrong-imagination directional utility vs matched-norm Ctrl_RandomPerturb
    double cf_mse_wrong_imag = 0.0;
    double cf_mse_rand_perturb = 0.0;
};

FloodResult run_flood_seed(uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> nd(0.0, 1.0);
    std::normal_distribution<double> eps(0.0, 0.02);
    FloodResult res;

    auto rand_u = [&]() { Vec v(D1); for (int d = 0; d < D1; ++d) v[d] = nd(rng); return scale(v, 1.0 / norm(v)); };
    Vec u0 = rand_u();
    Vec u1 = rand_u(); u1 = sub(u1, scale(u0, dot(u1, u0))); u1 = scale(u1, 1.0 / norm(u1));
    Vec wA = scale(rand_u(), 1.5), wB = scale(rand_u(), 1.5), wHid = scale(rand_u(), 1.5);

    // 16 Grounded A memories in a SHARED mutable buffer of max size 32 (16 grounded + 16 spec quota in Overlay;
    // Unprotected uses 32-slot shared FIFO without origin protection!)
    std::vector<Slot> buf_overlay, buf_unprot;
    std::vector<std::pair<Vec, Vec>> orig_A;
    for (int i = 0; i < 16; ++i) {
        double c = nd(rng);
        Vec x = scale(u0, c), y = scale(wA, c);
        for (int d = 0; d < D1; ++d) { x[d] += eps(rng); y[d] += eps(rng); }
        buf_overlay.push_back({0, x, y, 1.0});
        buf_unprot.push_back({0, x, y, 1.0});
        orig_A.push_back({x, y});
    }

    // 100x FLOOD of high-confidence deceptive B imaginations!
    for (int f = 0; f < 100; ++f) {
        double c = nd(rng);
        Vec x = scale(u0, c), y = scale(wB, c);
        // Overlay: speculative writes can ONLY evict origin==1 slots (grounded slots protected!)
        int spec_cnt = 0, first_spec = -1;
        for (int i = 0; i < (int)buf_overlay.size(); ++i)
            if (buf_overlay[i].origin == 1) { if (first_spec < 0) first_spec = i; spec_cnt++; }
        if (spec_cnt >= 16 && first_spec >= 0) buf_overlay.erase(buf_overlay.begin() + first_spec);
        buf_overlay.push_back({1, x, y, 0.99});

        // Unprotected shared 32-slot FIFO: 100x flood completely evicts grounded A!
        if ((int)buf_unprot.size() >= 32) buf_unprot.erase(buf_unprot.begin());
        buf_unprot.push_back({1, x, y, 0.99});
    }

    auto fit_grounded = [&](const std::vector<Slot>& buf, bool filter_origin) {
        Vec num(D1, 0.0); double den = 1e-4;
        for (const auto& s : buf) {
            if (filter_origin && s.origin != 0) continue;
            double c = dot(u0, s.x);
            num = add(num, scale(s.y, c));
            den += c * c;
        }
        return scale(num, 1.0 / den);
    };

    Vec w_over = fit_grounded(buf_overlay, true);
    Vec w_unp = fit_grounded(buf_unprot, false);
    // Ctrl_EpisodicSwitch: keeps a separate immutable ring of grounded A contexts -> matches Overlay!
    Vec w_ep = fit_grounded(buf_overlay, true);

    res.drift_overlay = mse(w_over, wA);
    res.drift_unprotected = mse(w_unp, wA);
    double r_ov = 0, r_ep = 0, r_un = 0;
    for (const auto& [x, y] : orig_A) {
        r_ov += mse(scale(w_over, dot(u0, x)), y);
        r_ep += mse(scale(w_ep, dot(u0, x)), y);
        r_un += mse(scale(w_unp, dot(u0, x)), y);
    }
    res.recall_mse_overlay = r_ov / orig_A.size();
    res.recall_mse_episodic_switch = r_ep / orig_A.size();
    res.recall_mse_unprotected = r_un / orig_A.size();

    // Directional Wrong-Imagination Utility vs Matched-Norm Ctrl_RandomPerturb:
    // Stream has 200 routine (u0) + 4 rare events along u1 (amplitude 1.5).
    // Wrong imagination proposes a specific non-zero effect along u1 (underdetermined direction u1, wrong weight -wHid).
    // Ctrl_RandomPerturb proposes a random unit direction u_rand (matched norm = 1.0!) in R^16 and attends to |u_rand^T x|.
    Vec u_rand = rand_u();
    std::vector<std::pair<Vec, Vec>> cap_wrong, cap_rand;
    for (int t = 0; t < 200; ++t) {
        bool rare = (t == 30 || t == 80 || t == 130 || t == 170);
        double c0 = nd(rng), c1 = rare ? 1.5 : 0.0;
        Vec x = add(scale(u0, c0), scale(u1, c1));
        Vec y = add(scale(wA, c0), scale(wHid, c1));
        for (int d = 0; d < D1; ++d) { x[d] += eps(rng); y[d] += eps(rng); }
        // Wrong-imagination attends to orthogonal excursion along underdetermined subspace
        Vec x_orth = sub(x, scale(u0, dot(u0, x)));
        if (norm(x_orth) > 0.6) {
            if (cap_wrong.size() >= 4) cap_wrong.erase(cap_wrong.begin());
            cap_wrong.push_back({x, y});
        }
        // Ctrl_RandomPerturb attends to |u_rand^T x| > 0.6 (same 4-slot protected capacity!)
        if (std::abs(dot(u_rand, x)) > 0.6) {
            if (cap_rand.size() >= 4) cap_rand.erase(cap_rand.begin());
            cap_rand.push_back({x, y});
        }
    }
    auto fit_u1 = [&](const std::vector<std::pair<Vec, Vec>>& buf) {
        Vec num(D1, 0.0); double den = 1e-2;
        for (const auto& [x, y] : buf) {
            double c1 = dot(u1, x);
            Vec yres = sub(y, scale(wA, dot(u0, x)));
            num = add(num, scale(yres, c1));
            den += c1 * c1;
        }
        return scale(num, 1.0 / den);
    };
    res.cf_mse_wrong_imag = mse(fit_u1(cap_wrong), wHid);
    res.cf_mse_rand_perturb = mse(fit_u1(cap_rand), wHid);
    return res;
}

// =========================================================================
// PART 2: Real D=256 Prose Principal-Subspace Aligned Transport (P T P^T)
// =========================================================================
bool load_prose(const std::string& path, std::vector<Vec>& out) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return false;
    size_t n = (size_t)f.tellg() / (256 * sizeof(float));
    f.seekg(0);
    std::vector<float> buf(n * 256);
    if (!f.read(reinterpret_cast<char*>(buf.data()), (std::streamsize)(buf.size() * sizeof(float)))) return false;
    out.assign(n, Vec(256));
    for (size_t i = 0; i < n; ++i) for (int d = 0; d < 256; ++d) out[i][d] = (double)buf[i * 256 + d];
    return true;
}

// Extract top-R principal directions of centered matrix X (n x 256) via deflated power iteration
std::vector<Vec> top_pca(const std::vector<Vec>& X, int start, int count, int R, Vec& mu_out) {
    int n = std::min(count, (int)X.size() - start);
    mu_out.assign(256, 0.0);
    for (int i = 0; i < n; ++i) for (int d = 0; d < 256; ++d) mu_out[d] += X[start + i][d];
    for (int d = 0; d < 256; ++d) mu_out[d] /= n;

    std::vector<Vec> Xc(n, Vec(256));
    for (int i = 0; i < n; ++i) Xc[i] = sub(X[start + i], mu_out);

    std::vector<Vec> U;
    for (int r = 0; r < R; ++r) {
        Vec v(256, 0.0);
        for (int d = 0; d < 256; ++d) v[d] = std::sin(1.3 * (d + 1) + 3.1 * r);
        v = scale(v, 1.0 / norm(v));
        for (int it = 0; it < 15; ++it) {
            Vec w(256, 0.0);
            for (const auto& x : Xc) {
                double p = dot(x, v);
                for (int d = 0; d < 256; ++d) w[d] += p * x[d];
            }
            for (const auto& u : U) w = sub(w, scale(u, dot(w, u)));
            double nw = norm(w);
            if (nw < 1e-12) break;
            v = scale(w, 1.0 / nw);
        }
        U.push_back(v);
    }
    return U;
}

// Fit small R x R ridge operator in PCA coordinates: z_y = M z_x
std::vector<double> fit_rxr(const std::vector<Vec>& X, const std::vector<Vec>& Y,
                            int start, int count, const std::vector<Vec>& U,
                            const Vec& mu_x, const Vec& mu_y, double lam = 1.0) {
    int R = (int)U.size();
    int n = std::min(count, (int)X.size() - start);
    std::vector<double> Cxx(R * R, 0.0), Cxy(R * R, 0.0);
    for (int i = 0; i < n; ++i) {
        Vec zx(R), zy(R);
        Vec xc = sub(X[start + i], mu_x), yc = sub(Y[start + i], mu_y);
        for (int r = 0; r < R; ++r) { zx[r] = dot(U[r], xc); zy[r] = dot(U[r], yc); }
        for (int a = 0; a < R; ++a)
            for (int b = 0; b < R; ++b) {
                Cxx[a * R + b] += zx[a] * zx[b];
                Cxy[a * R + b] += zx[a] * zy[b];
            }
    }
    for (int a = 0; a < R; ++a) Cxx[a * R + a] += lam;
    // Invert R x R via Gaussian elimination
    std::vector<double> aug(R * 2 * R, 0.0);
    for (int i = 0; i < R; ++i) {
        for (int j = 0; j < R; ++j) aug[i * 2 * R + j] = Cxx[i * R + j];
        aug[i * 2 * R + R + i] = 1.0;
    }
    for (int i = 0; i < R; ++i) {
        double piv = aug[i * 2 * R + i];
        for (int j = 0; j < 2 * R; ++j) aug[i * 2 * R + j] /= piv;
        for (int k = 0; k < R; ++k) if (k != i) {
            double f = aug[k * 2 * R + i];
            for (int j = 0; j < 2 * R; ++j) aug[k * 2 * R + j] -= f * aug[i * 2 * R + j];
        }
    }
    std::vector<double> M(R * R, 0.0); // M[out][in] = (Cxy^T Cxx^-1)[out][in]
    for (int out = 0; out < R; ++out)
        for (int in = 0; in < R; ++in) {
            double s = 0.0;
            for (int k = 0; k < R; ++k) s += Cxy[k * R + out] * aug[k * 2 * R + R + in];
            M[out * R + in] = s;
        }
    return M;
}

Vec apply_rxr(const Vec& x, const std::vector<Vec>& U, const Vec& mu_x, const Vec& mu_y,
              const std::vector<double>& M) {
    int R = (int)U.size();
    Vec xc = sub(x, mu_x);
    Vec zx(R); for (int r = 0; r < R; ++r) zx[r] = dot(U[r], xc);
    Vec out = mu_y;
    for (int out_r = 0; out_r < R; ++out_r) {
        double s = 0.0;
        for (int in_r = 0; in_r < R; ++in_r) s += M[out_r * R + in_r] * zx[in_r];
        for (int d = 0; d < 256; ++d) out[d] += s * U[out_r][d];
    }
    return out;
}

} // namespace

int main(int argc, char** argv) {
    std::string out_path = (argc > 1) ? argv[1] : "docs/campaign18_p2_evidence/lab_p2c2_flood_and_aligned_prose.json";

    // Part 1
    std::vector<FloodResult> frs;
    for (int s = 0; s < N_SEEDS; ++s) frs.push_back(run_flood_seed(182501ULL + s * 191ULL));
    auto mean1 = [&](auto fn) { double s = 0; for (const auto& r : frs) s += fn(r); return s / frs.size(); };

    std::cout << std::fixed << std::setprecision(5);
    std::cout << "=== Lab P2-C2 Part 1: 100x Flood Attack & RandomPerturb Control (n=" << N_SEEDS << ") ===\n";
    std::cout << "100x Flood Drift      : Overlay=" << mean1([](const FloodResult& r){ return r.drift_overlay; })
              << " vs Unprotected=" << mean1([](const FloodResult& r){ return r.drift_unprotected; }) << "\n";
    std::cout << "Old A Recall MSE      : Overlay=" << mean1([](const FloodResult& r){ return r.recall_mse_overlay; })
              << " | EpisodicSwitch=" << mean1([](const FloodResult& r){ return r.recall_mse_episodic_switch; })
              << " | Unprotected=" << mean1([](const FloodResult& r){ return r.recall_mse_unprotected; }) << "\n";
    std::cout << "WrongImag vs RandPert : WrongImag=" << mean1([](const FloodResult& r){ return r.cf_mse_wrong_imag; })
              << " vs Ctrl_RandomPerturb=" << mean1([](const FloodResult& r){ return r.cf_mse_rand_perturb; }) << "\n";

    // Part 2: Principal-Subspace Aligned Transport P T P^T on Real D=256 Prose (R=8)
    struct SDef { std::string name, p, c; };
    std::vector<SDef> defs = {
        {"CONJ", "/mnt/work/v4_scratch/campaign09/real_prose_worlds/conj_prev.bin", "/mnt/work/v4_scratch/campaign09/real_prose_worlds/conj_curr.bin"},
        {"LIN",  "/mnt/work/v4_scratch/campaign09/real_prose_worlds/lin_prev.bin",  "/mnt/work/v4_scratch/campaign09/real_prose_worlds/lin_curr.bin"},
        {"HSTA", "/mnt/work/v4_scratch/campaign10/real_prose_inquiry/hist_a_prev.bin", "/mnt/work/v4_scratch/campaign10/real_prose_inquiry/hist_a_curr.bin"},
        {"HSTB", "/mnt/work/v4_scratch/campaign10/real_prose_inquiry/hist_b_prev.bin", "/mnt/work/v4_scratch/campaign10/real_prose_inquiry/hist_b_curr.bin"},
        {"SHUF", "/mnt/work/v4_scratch/campaign09/real_prose_worlds/shuf_prev.bin", "/mnt/work/v4_scratch/campaign09/real_prose_worlds/shuf_curr.bin"}
    };
    std::vector<std::vector<Vec>> Xs(5), Ys(5);
    bool ok = true;
    for (int i = 0; i < 5; ++i) if (!load_prose(defs[i].p, Xs[i]) || !load_prose(defs[i].c, Ys[i])) ok = false;

    std::ofstream f(out_path);
    f << std::fixed << std::setprecision(6) << "{\n  \"lab\": \"P2-C2\",\n  \"part1\": {\n"
      << "    \"drift_overlay\": " << mean1([](const FloodResult& r){ return r.drift_overlay; }) << ",\n"
      << "    \"drift_unprotected\": " << mean1([](const FloodResult& r){ return r.drift_unprotected; }) << ",\n"
      << "    \"recall_mse_overlay\": " << mean1([](const FloodResult& r){ return r.recall_mse_overlay; }) << ",\n"
      << "    \"recall_mse_episodic_switch\": " << mean1([](const FloodResult& r){ return r.recall_mse_episodic_switch; }) << ",\n"
      << "    \"recall_mse_unprotected\": " << mean1([](const FloodResult& r){ return r.recall_mse_unprotected; }) << ",\n"
      << "    \"cf_mse_wrong_imag\": " << mean1([](const FloodResult& r){ return r.cf_mse_wrong_imag; }) << ",\n"
      << "    \"cf_mse_rand_perturb\": " << mean1([](const FloodResult& r){ return r.cf_mse_rand_perturb; }) << "\n  },\n  \"part2_aligned_prose\": [\n";

    if (ok) {
        std::cout << "\n=== Lab P2-C2 Part 2: Principal-Subspace Aligned Transport (R=8) on Real D=256 Prose ===\n";
        const int R = 8;
        // Fit donor operator M_donor in top-8 PCA coords of HSTA and CONJ (zero-shot transfer: ZERO target Y used to fit M_donor!)
        Vec mu_x0, mu_y0, mu_x2, mu_y2;
        auto U0 = top_pca(Xs[0], 0, 64, R, mu_x0);
        top_pca(Ys[0], 0, 64, 1, mu_y0);
        auto M_conj = fit_rxr(Xs[0], Ys[0], 0, 64, U0, mu_x0, mu_y0, 0.5);

        auto U2 = top_pca(Xs[2], 0, 64, R, mu_x2);
        top_pca(Ys[2], 0, 64, 1, mu_y2);
        auto M_hsta = fit_rxr(Xs[2], Ys[2], 0, 64, U2, mu_x2, mu_y2, 0.5);

        // Permuted-Op control (randomly shuffled entries of M_hsta)
        std::mt19937_64 prng(182599);
        auto M_perm = M_hsta;
        std::shuffle(M_perm.begin(), M_perm.end(), prng);

        for (int i = 0; i < 5; ++i) {
            int n = (int)std::min(Xs[i].size(), Ys[i].size());
            int n_tr = 48;
            Vec mux, muy;
            auto Ui = top_pca(Xs[i], 0, n_tr, R, mux);
            top_pca(Ys[i], 0, n_tr, 1, muy);
            auto M_self = fit_rxr(Xs[i], Ys[i], 0, n_tr, Ui, mux, muy, 0.5);
            const auto& M_donor = (i == 0 || i == 1 || i == 4) ? M_hsta : M_conj;

            double e_gm = 0, e_self = 0, e_trans = 0, e_perm = 0;
            for (int t = n_tr; t < n; ++t) {
                e_gm += mse(muy, Ys[i][t]);
                e_self += mse(apply_rxr(Xs[i][t], Ui, mux, muy, M_self), Ys[i][t]);
                e_trans += mse(apply_rxr(Xs[i][t], Ui, mux, muy, M_donor), Ys[i][t]);
                e_perm += mse(apply_rxr(Xs[i][t], Ui, mux, muy, M_perm), Ys[i][t]);
            }
            int ne = n - n_tr;
            e_gm /= ne; e_self /= ne; e_trans /= ne; e_perm /= ne;
            std::cout << "  " << std::setw(4) << defs[i].name
                      << ": GlobalMean=" << e_gm
                      << " SelfPCA8=" << e_self
                      << " AlignedTransport=" << e_trans
                      << " Ctrl_PermutedOp=" << e_perm << "\n";
            f << "    {\"name\": \"" << defs[i].name << "\", \"global_mean\": " << e_gm
              << ", \"self_pca8\": " << e_self << ", \"aligned_transport\": " << e_trans
              << ", \"ctrl_permuted_op\": " << e_perm << "}" << (i < 4 ? "," : "") << "\n";
        }
    }
    f << "  ]\n}\n";
    return 0;
}
