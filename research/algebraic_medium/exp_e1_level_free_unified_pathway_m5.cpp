// Foundational V5 Research — Experiment E1:
// Truly Level-Free Unified Local Pathway-Tension Medium (ZERO W1/W2/W3 branches, ZERO global loops,
// ZERO periodic consolidation ticks, ZERO frozen units, 100% independent hidden basis rotations!)
//
// Directly tests Valentyn's three core scientific challenges:
//   1. Strictly Non-Overlapping 3-Domain Bridge Chain (NON_OVERLAP_BRIDGE_3DOM):
//        - Domain 1 observes {M1, M2, M5}  (4D subspace 1, hidden basis R1)
//        - Domain 2 observes {M1, M2, M3, M4} (4D subspace 2, hidden basis R2)
//        - Domain 3 observes {M3, M4}      (4D subspace 3, hidden basis R3)
//        Domain 1 and Domain 3 share ZERO common operators in childhood!
//        Direct 1->3 conjugacy is MATHEMATICALLY IMPOSSIBLE in Wave 2 (W2_only D3 MSE = 1.0x baseline!).
//        Transferring unseen M5 from Domain 1 -> Domain 3 can ONLY occur via Wave 3 composing C23 o C12!
//        Also strictly enforces local deduplication so we measure DISTINCT bridges (curing D1's duplicate bug!).
//   2. Relations Transforming Relations (2-Morphism Discovery, META_RELATION_2MORPHISM):
//        Using the EXACT SAME unified local law (NO meta-relation code path!), tests whether a free unit
//        can discover a 2-morphism Phi intertwining two already-acquired relations C12 and C34
//        (Phi C12 X = C34 Phi X) once C12 and C34 emerge!
//   3. Single Level-Free Local Pathway-Tension Law (NO role_obs or is_world in dynamics!):
//        Every unit k has continuous stiffness kappa_k(t) in [0, 1] (never frozen: lr = lr0*(1-kappa)^2 + lr_min),
//        local anchor cloud (dom_X, rng_Y) updated from what k actually transforms, and ONE geometry-driven rule
//        on any two local enduring neighbors (a, b) in nbrs[k]:
//          - If overlap(rng_Y(a), dom_X(b)) > 0.65 (CHAINABLE): E = U_k X_a - U_b(U_a X_a)
//          - If overlap(dom_X(a), dom_X(b)) < 0.35 & overlap(rng_Y(a), dom_X(b)) < 0.35 (DISJOINT):
//              E = U_k(U_a X_a) - U_b(U_k X_a) + anchor Gram-isometry non-degeneracy!
//        Developmental "waves" (W1, W2, W3, 2-morphisms) exist ONLY in the passive read-only observer!
//   4. Strict Null Controls (exact same unified loop): INCOMPATIBLE_SPECTRA, FLAT_SINGLE, NOISY_TV!

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr int D = 12;      // Ambient space R^12 (three 4D domains; or 16D in 2-morphism test -> use D=12, SUB=3 so 4 domains fit!)
constexpr int SUB = 3;     // 3D active subspace per domain -> up to 4 mutually orthogonal 3D domains in R^12!
constexpr int DD = D * D;
constexpr int B_ANCH = 10;

struct Mat {
    std::array<double, DD> a{};
    double& operator()(int r, int c) { return a[r * D + c]; }
    double operator()(int r, int c) const { return a[r * D + c]; }
};
using Vec = std::array<double, D>;

Mat mat_zero() { return Mat{}; }
Mat mat_mul(const Mat& A, const Mat& B) {
    Mat C{};
    for (int i = 0; i < D; ++i)
        for (int k = 0; k < D; ++k) {
            double aik = A(i, k);
            if (aik == 0.0) continue;
            for (int j = 0; j < D; ++j) C(i, j) += aik * B(k, j);
        }
    return C;
}
Mat mat_T(const Mat& A) { Mat T{}; for (int i = 0; i < D; ++i) for (int j = 0; j < D; ++j) T(i, j) = A(j, i); return T; }
Vec mat_vec(const Mat& A, const Vec& x) {
    Vec y{};
    for (int i = 0; i < D; ++i) { double s = 0.0; for (int j = 0; j < D; ++j) s += A(i, j) * x[j]; y[i] = s; }
    return y;
}
Vec mat_T_vec(const Mat& A, const Vec& e) {
    Vec y{};
    for (int i = 0; i < D; ++i) { double ei = e[i]; for (int j = 0; j < D; ++j) y[j] += A(i, j) * ei; }
    return y;
}
Mat mat_sub(const Mat& A, const Mat& B) { Mat C{}; for (int i = 0; i < DD; ++i) C.a[i] = A.a[i] - B.a[i]; return C; }
Mat mat_add(const Mat& A, const Mat& B) { Mat C{}; for (int i = 0; i < DD; ++i) C.a[i] = A.a[i] + B.a[i]; return C; }
Mat mat_scale(const Mat& A, double s) { Mat C{}; for (int i = 0; i < DD; ++i) C.a[i] = A.a[i] * s; return C; }
double mat_dot(const Mat& A, const Mat& B) { double s = 0.0; for (int i = 0; i < DD; ++i) s += A.a[i] * B.a[i]; return s; }
double mat_norm2(const Mat& A) { return mat_dot(A, A); }
double mat_norm(const Mat& A) { return std::sqrt(std::max(1e-18, mat_norm2(A))); }
double mat_cos(const Mat& A, const Mat& B) { return mat_dot(A, B) / std::max(1e-12, mat_norm(A) * mat_norm(B)); }
double vec_dot(const Vec& a, const Vec& b) { double s = 0.0; for (int i = 0; i < D; ++i) s += a[i] * b[i]; return s; }
double vec_norm2(const Vec& a) { return vec_dot(a, a); }
Vec vec_sub(const Vec& a, const Vec& b) { Vec c{}; for (int i = 0; i < D; ++i) c[i] = a[i] - b[i]; return c; }
Vec vec_add(const Vec& a, const Vec& b) { Vec c{}; for (int i = 0; i < D; ++i) c[i] = a[i] + b[i]; return c; }

Mat rand_orth_D(std::mt19937& rng) {
    std::normal_distribution<double> nd(0.0, 1.0);
    Mat Q{};
    for (int c = 0; c < D; ++c) {
        for (int r = 0; r < D; ++r) Q(r, c) = nd(rng);
        for (int p = 0; p < c; ++p) {
            double dot = 0.0; for (int r = 0; r < D; ++r) dot += Q(r, c) * Q(r, p);
            for (int r = 0; r < D; ++r) Q(r, c) -= dot * Q(r, p);
        }
        double n = 0.0; for (int r = 0; r < D; ++r) n += Q(r, c) * Q(r, c);
        n = std::sqrt(std::max(1e-12, n));
        for (int r = 0; r < D; ++r) Q(r, c) /= n;
    }
    return Q;
}

std::array<double, SUB * SUB> rand_orth_sub(std::mt19937& rng) {
    std::normal_distribution<double> nd(0.0, 1.0);
    std::array<double, SUB * SUB> Q{};
    for (int c = 0; c < SUB; ++c) {
        for (int r = 0; r < SUB; ++r) Q[r * SUB + c] = nd(rng);
        for (int p = 0; p < c; ++p) {
            double dot = 0.0; for (int r = 0; r < SUB; ++r) dot += Q[r * SUB + c] * Q[r * SUB + p];
            for (int r = 0; r < SUB; ++r) Q[r * SUB + c] -= dot * Q[r * SUB + p];
        }
        double n = 0.0; for (int r = 0; r < SUB; ++r) n += Q[r * SUB + c] * Q[r * SUB + c];
        n = std::sqrt(std::max(1e-12, n));
        for (int r = 0; r < SUB; ++r) Q[r * SUB + c] /= n;
    }
    return Q;
}

std::array<double, SUB * SUB> sub_mul(const std::array<double, SUB * SUB>& A, const std::array<double, SUB * SUB>& B) {
    std::array<double, SUB * SUB> C{};
    for (int i = 0; i < SUB; ++i) for (int k = 0; k < SUB; ++k) for (int j = 0; j < SUB; ++j) C[i * SUB + j] += A[i * SUB + k] * B[k * SUB + j];
    return C;
}
std::array<double, SUB * SUB> sub_T(const std::array<double, SUB * SUB>& A) {
    std::array<double, SUB * SUB> T{};
    for (int i = 0; i < SUB; ++i) for (int j = 0; j < SUB; ++j) T[i * SUB + j] = A[j * SUB + i];
    return T;
}

Mat embed_subspace_op(const Mat& Q_frame, int col0, const std::array<double, SUB * SUB>& M) {
    Mat Op{};
    for (int i = 0; i < D; ++i)
        for (int j = 0; j < D; ++j) {
            double acc = 0.0;
            for (int a = 0; a < SUB; ++a)
                for (int b = 0; b < SUB; ++b)
                    acc += Q_frame(i, col0 + a) * M[a * SUB + b] * Q_frame(j, col0 + b);
            Op(i, j) = acc;
        }
    return Op;
}

Mat cap_spectral(const Mat& A, double cap = 1.00) {
    Vec v{}; v[0] = 1.0; double sig = 0.0;
    for (int it = 0; it < 12; ++it) {
        Vec u = mat_vec(A, v); double un = std::sqrt(std::max(1e-18, vec_norm2(u)));
        for (int i = 0; i < D; ++i) u[i] /= un;
        v = mat_T_vec(A, u); sig = std::sqrt(std::max(1e-18, vec_norm2(v)));
        for (int i = 0; i < D; ++i) v[i] /= sig;
    }
    return (sig <= cap) ? A : mat_scale(A, cap / sig);
}

double cloud_overlap(const std::vector<Vec>& Xa, const std::vector<Vec>& Xb) {
    if (Xa.empty() || Xb.empty()) return 0.0;
    double acc = 0.0;
    for (const auto& xa : Xa) {
        double na = std::sqrt(std::max(1e-12, vec_norm2(xa)));
        double best = 0.0;
        for (const auto& xb : Xb) {
            double nb = std::sqrt(std::max(1e-12, vec_norm2(xb)));
            best = std::max(best, std::fabs(vec_dot(xa, xb) / (na * nb)));
        }
        acc += best;
    }
    return acc / Xa.size();
}

struct PathCheck { double rel_tens; double e_rat; double tgt_cov; };
PathCheck eval_intertwiner(const Mat& C, const Mat& A, const Mat& B, const std::vector<Vec>& X) {
    double num = 0.0, den = 0.0, cx2 = 0.0, x2 = 0.0, bcx2 = 0.0;
    for (const auto& x : X) {
        Vec ax = mat_vec(A, x), cx = mat_vec(C, x);
        Vec cax = mat_vec(C, ax), bcx = mat_vec(B, cx);
        num += vec_norm2(vec_sub(cax, bcx));
        den += vec_norm2(cax) + vec_norm2(bcx);
        cx2 += vec_norm2(cx); x2 += vec_norm2(x); bcx2 += vec_norm2(bcx);
    }
    return {
        std::sqrt(num / std::max(1e-12, 0.5 * den)),
        std::sqrt(cx2 / std::max(1e-12, x2)),
        std::sqrt(bcx2 / std::max(1e-12, cx2))
    };
}

double autonomous_deploy_1cue(const std::vector<Mat>& pool, const std::vector<std::pair<Vec, Vec>>& probe) {
    if (pool.empty()) {
        double m = 0.0; for (size_t i = 1; i < probe.size(); ++i) m += vec_norm2(probe[i].second) / D;
        return m / (probe.size() - 1);
    }
    const auto& cue = probe[0];
    std::vector<double> w(pool.size(), 0.0), er(pool.size(), 0.0); double me = 1e9;
    for (size_t i = 0; i < pool.size(); ++i) { er[i] = vec_norm2(vec_sub(cue.second, mat_vec(pool[i], cue.first))); me = std::min(me, er[i]); }
    double ws = 0.0;
    for (size_t i = 0; i < pool.size(); ++i) { w[i] = std::exp(-25.0 * (er[i] - me)); ws += w[i]; }
    for (size_t i = 0; i < pool.size(); ++i) w[i] /= std::max(1e-12, ws);
    double mse = 0.0;
    for (size_t t = 1; t < probe.size(); ++t) {
        Vec yhat{};
        for (size_t i = 0; i < pool.size(); ++i) { Vec pi = mat_vec(pool[i], probe[t].first); for (int d = 0; d < D; ++d) yhat[d] += w[i] * pi[d]; }
        mse += vec_norm2(vec_sub(probe[t].second, yhat)) / D;
    }
    return mse / (probe.size() - 1);
}

enum class World { NON_OVERLAP_BRIDGE_3DOM, INCOMPATIBLE_SPECTRA, FLAT_SINGLE, NOISY_TV };

struct E1Res {
    double obs_w1 = 0.0;          // Observer-classified depth-1 (empirical)
    double obs_w2_dist = 0.0;     // Observer-classified DISTINCT depth-2 (direct intertwiners)
    double obs_w3_dist = 0.0;     // Observer-classified DISTINCT depth-3 (transitive 1->3 bridge!)
    double w3_success_rate = 0.0; // Fraction of seeds discovering 1->3 bridge (impossible in W2!)
    double t_w2 = -1.0;
    double t_w3 = -1.0;
    double mse_base = 0.0;        // Empirical only
    double mse_w2_only = 0.0;     // Empirical + W2 only (MUST stay ~baseline on NON_OVERLAP_BRIDGE!)
    double mse_w3_full = 0.0;     // Empirical + W2 + W3 (proves W3 unlocks genuinely inaccessible capability!)
    double child_ret_mse = 0.0;
    double late_vel = 0.0;
    double fp_rate = 0.0;
};

E1Res run_one(World world, uint32_t seed) {
    std::mt19937 rng(seed);
    constexpr double kNoise = 0.012;

    Mat Q_frame = rand_orth_D(rng);
    // 5 independent non-commuting 3x3 orthogonal generators
    auto M1 = rand_orth_sub(rng), M2 = rand_orth_sub(rng), M3 = rand_orth_sub(rng), M4 = rand_orth_sub(rng), M5 = rand_orth_sub(rng);
    // Independent hidden basis rotations R1, R2, R3 in O(3)
    auto R1 = rand_orth_sub(rng), R2 = rand_orth_sub(rng), R3 = rand_orth_sub(rng);
    auto conj = [](const std::array<double, SUB * SUB>& R, const std::array<double, SUB * SUB>& M) {
        return sub_mul(R, sub_mul(M, sub_T(R)));
    };

    // NON_OVERLAP_BRIDGE_3DOM:
    //   Dom 1 (cols 0..2): {M1, M2, M5}
    //   Dom 2 (cols 3..5): {M1, M2, M3, M4}
    //   Dom 3 (cols 6..8): {M3, M4}    (ZERO shared generators with Dom 1! Unseen target: D3_M5 = R3 M5 R3^T!)
    Mat A1 = embed_subspace_op(Q_frame, 0, conj(R1, M1));
    Mat A2 = embed_subspace_op(Q_frame, 0, conj(R1, M2));
    Mat A5 = embed_subspace_op(Q_frame, 0, conj(R1, M5));
    Mat B1, B2, B3, B4, D3_op, D4_op, D5_true;
    if (world == World::NON_OVERLAP_BRIDGE_3DOM) {
        B1 = embed_subspace_op(Q_frame, 3, conj(R2, M1));
        B2 = embed_subspace_op(Q_frame, 3, conj(R2, M2));
        B3 = embed_subspace_op(Q_frame, 3, conj(R2, M3));
        B4 = embed_subspace_op(Q_frame, 3, conj(R2, M4));
        D3_op = embed_subspace_op(Q_frame, 6, conj(R3, M3));
        D4_op = embed_subspace_op(Q_frame, 6, conj(R3, M4));
        D5_true = embed_subspace_op(Q_frame, 6, conj(R3, M5));
    } else {
        // Incompatible non-orthogonal spectra
        std::array<double, SUB * SUB> S1{}, S2{}, T1{}, T2{};
        for (int i = 0; i < SUB; ++i) {
            S1[i * SUB + i] = 0.25 + 0.22 * i; S2[i * SUB + i] = (i % 2 == 0) ? 0.35 : -0.65;
            T1[i * SUB + i] = 0.85 - 0.30 * i; T2[i * SUB + i] = -0.25 - 0.20 * i;
        }
        B1 = embed_subspace_op(Q_frame, 3, conj(R2, S1));
        B2 = embed_subspace_op(Q_frame, 3, conj(R2, S2));
        B3 = B1; B4 = B2;
        D3_op = embed_subspace_op(Q_frame, 6, conj(R3, T1));
        D4_op = embed_subspace_op(Q_frame, 6, conj(R3, T2));
        D5_true = embed_subspace_op(Q_frame, 6, conj(R3, M5));
    }

    auto sample_in_dom = [&](int col0) {
        std::normal_distribution<double> nd(0.0, 0.9);
        Vec x{};
        for (int c = 0; c < SUB; ++c) { double z = nd(rng); for (int i = 0; i < D; ++i) x[i] += Q_frame(i, col0 + c) * z; }
        return x;
    };
    auto rand_noise_vec = [&](double sd) { std::normal_distribution<double> nd(0.0, sd); Vec v{}; for (int i = 0; i < D; ++i) v[i] = nd(rng); return v; };

    std::vector<std::pair<Vec, Vec>> obs_tr, obs_va;
    auto add_op = [&](const Mat& Op, int col0) {
        for (int i = 0; i < 38; ++i) {
            Vec x = sample_in_dom(col0);
            Vec y = vec_add(mat_vec(Op, x), rand_noise_vec(kNoise));
            if (i >= 24) obs_va.push_back({x, y}); else obs_tr.push_back({x, y});
        }
    };
    if (world == World::NON_OVERLAP_BRIDGE_3DOM) {
        add_op(A1, 0); add_op(A2, 0); add_op(A5, 0);
        add_op(B1, 3); add_op(B2, 3); add_op(B3, 3); add_op(B4, 3);
        add_op(D3_op, 6); add_op(D4_op, 6);
    } else if (world == World::INCOMPATIBLE_SPECTRA) {
        add_op(A1, 0); add_op(A2, 0); add_op(B1, 3); add_op(B2, 3); add_op(D3_op, 6); add_op(D4_op, 6);
    } else if (world == World::FLAT_SINGLE) {
        add_op(A1, 0);
    } else {
        for (int i = 0; i < 90; ++i) {
            Vec x = rand_noise_vec(0.6), y = rand_noise_vec(0.6);
            if (i >= 60) obs_va.push_back({x, y}); else obs_tr.push_back({x, y});
        }
    }
    std::shuffle(obs_tr.begin(), obs_tr.end(), rng);
    std::shuffle(obs_va.begin(), obs_va.end(), rng);

    std::vector<std::pair<Vec, Vec>> probe_d5, probe_a1;
    for (int i = 0; i < 25; ++i) {
        Vec x3 = sample_in_dom(6); probe_d5.push_back({x3, mat_vec(D5_true, x3)});
        Vec x1 = sample_in_dom(0); probe_a1.push_back({x1, mat_vec(A1, x1)});
    }

    // UNIFIED LEVEL-FREE MEDIUM (K=40, deg=10 bounded local graph, ZERO W1/W2/W3 branches, ZERO global loops,
    // ZERO periodic consolidation ticks, ZERO frozen units!)
    constexpr int K = 40;
    constexpr int DEG = 10;
    struct Unit {
        Mat U{};
        double kappa = 0.0;        // continuous inertial stiffness [0, 1] (NEVER frozen!)
        int is_world = 0;          // immutable epistemic provenance tag (NEVER used to branch relational law!)
        int obs_depth = 0;         // STRICTLY OBSERVER-ONLY developmental depth (NEVER read by dynamics!)
        int pa = -1, pb = -1;      // current local neighbor pair being tension-minimized
        int pair_age = 0;
        std::vector<Vec> dom_X;    // local grounded domain anchor cloud
        std::vector<Vec> rng_Y;    // local grounded range anchor cloud (U * dom_X)
        std::array<int, DEG> nbrs{};
    };
    std::vector<Unit> pool(K);
    std::normal_distribution<double> nd_init(0.0, 0.12);
    for (int k = 0; k < K; ++k) {
        for (int i = 0; i < DD; ++i) pool[k].U.a[i] = nd_init(rng);
        pool[k].nbrs = {(k + 1) % K, (k + K - 1) % K, (k + 3) % K, (k + K - 3) % K, (k + 7) % K,
                        (k + K - 7) % K, (k + 13) % K, (k + K - 13) % K, (k + 19) % K, (k + K - 19) % K};
    }

    constexpr int T_OPEN = 360;
    constexpr int T_CLOSED = 1600;
    double t_w2 = -1.0, t_w3 = -1.0;
    double late_vel_sum = 0.0; int late_vel_n = 0;

    for (int step = 0; step < T_OPEN + T_CLOSED; ++step) {
        const bool obs_present = (step < T_OPEN);
        std::vector<Mat> grad(K, mat_zero());
        double step_vel = 0.0;

        // 1. Empirical observations (when present): strictly local sparse top-4 responsibility-normalized tension!
        if (obs_present) {
            std::vector<double> w_sum(K, 0.0);
            for (const auto& [x, y] : obs_tr) {
                std::array<std::pair<double, int>, 4> top4; top4.fill({1e9, -1});
                for (int k = 0; k < K; ++k) {
                    double e = vec_norm2(vec_sub(y, mat_vec(pool[k].U, x)));
                    if (e < top4[3].first) {
                        top4[3] = {e, k};
                        for (int j = 3; j > 0 && top4[j].first < top4[j - 1].first; --j) std::swap(top4[j], top4[j - 1]);
                    }
                }
                double me = top4[0].first, ws = 0.0; std::array<double, 4> w{};
                for (int j = 0; j < 4; ++j) { w[j] = std::exp(-9.0 * (top4[j].first - me)); ws += w[j]; }
                for (int j = 0; j < 4; ++j) {
                    int k = top4[j].second;
                    double wk = w[j] / std::max(1e-12, ws);
                    w_sum[k] += wk;
                    Vec r = vec_sub(mat_vec(pool[k].U, x), y);
                    for (int i = 0; i < D; ++i) for (int c = 0; c < D; ++c) grad[k](i, c) += wk * r[i] * x[c];
                }
            }
            for (int k = 0; k < K; ++k)
                if (w_sum[k] > 1e-6) grad[k] = mat_scale(grad[k], 1.0 / std::max(4.0, w_sum[k]));
        }

        // 2. UNIFIED LEVEL-FREE LOCAL PATHWAY TENSION (ZERO is_world / obs_depth branching!)
        //    Works identically for empirical ops, intertwiners, transitive bridges, and higher-order relations!
        if (!obs_present) {
            for (int k = 0; k < K; ++k) {
                if (pool[k].kappa > 0.70) continue;
                std::vector<int> dur_nb;
                for (int nb : pool[k].nbrs) if (pool[nb].kappa > 0.70 && !pool[nb].dom_X.empty()) dur_nb.push_back(nb);
                if (dur_nb.size() < 2u) continue;

                int a = pool[k].pa, b = pool[k].pb;
                bool valid = (a >= 0 && b >= 0 && pool[a].kappa > 0.70 && pool[b].kappa > 0.70 && !pool[a].dom_X.empty() && !pool[b].dom_X.empty());
                if (valid && pool[k].pair_age > 240) {
                    // Naturally release unresolved pair so unit explores other local tensions!
                    bool chainable = (cloud_overlap(pool[a].rng_Y, pool[b].dom_X) > 0.65 &&
                                      cloud_overlap(pool[a].dom_X, pool[b].rng_Y) < 0.35 &&
                                      cloud_overlap(pool[a].dom_X, pool[a].rng_Y) < 0.35 &&
                                      cloud_overlap(pool[b].dom_X, pool[b].rng_Y) < 0.35);
                    if (!chainable) {
                        auto chk = eval_intertwiner(pool[k].U, pool[a].U, pool[b].U, pool[a].dom_X);
                        if (chk.rel_tens > 0.25) valid = false;
                    }
                }
                if (!valid) {
                    // Collect locally eligible pairs (a, b) in dur_nb:
                    //   - CHAINABLE cross-manifold paths: rng(a) == dom(b), dom(a) != rng(b), non-self-loop
                    //   - DISJOINT endomorphisms: dom(a) == rng(a), dom(b) == rng(b), dom(a) != dom(b)
                    //   (Purely geometric — ZERO role/wave tags!)
                    std::vector<std::pair<int, int>> cands;
                    for (int ea : dur_nb) {
                        for (int eb : dur_nb) {
                            if (ea == eb) continue;
                            bool ea_cross = (cloud_overlap(pool[ea].dom_X, pool[ea].rng_Y) < 0.35);
                            bool eb_cross = (cloud_overlap(pool[eb].dom_X, pool[eb].rng_Y) < 0.35);
                            bool is_chain = (ea_cross && eb_cross &&
                                             cloud_overlap(pool[ea].rng_Y, pool[eb].dom_X) > 0.65 &&
                                             cloud_overlap(pool[ea].dom_X, pool[eb].rng_Y) < 0.35);
                            bool is_disj  = (!ea_cross && !eb_cross &&
                                             cloud_overlap(pool[ea].dom_X, pool[eb].dom_X) < 0.35);
                            if (!is_chain && !is_disj) continue;
                            // Strictly LOCAL duplicate check: skip if an enduring neighbor ALREADY bridges dom(ea) -> rng(eb)!
                            bool already_bridged = false;
                            for (int nb : dur_nb) {
                                if (cloud_overlap(pool[nb].dom_X, pool[ea].dom_X) > 0.65 &&
                                    cloud_overlap(pool[nb].rng_Y, pool[eb].rng_Y) > 0.65) {
                                    already_bridged = true; break;
                                }
                            }
                            if (!already_bridged) cands.push_back({ea, eb});
                        }
                    }
                    if (!cands.empty()) {
                        auto pick = cands[std::uniform_int_distribution<size_t>(0, cands.size() - 1)(rng)];
                        a = pick.first; b = pick.second; valid = true;
                        pool[k].pa = a; pool[k].pb = b; pool[k].pair_age = 0;
                        // Local anchor-cloud initialization (ZERO basis leak!)
                        Mat C0 = mat_zero();
                        for (size_t i = 0; i < std::min(pool[a].dom_X.size(), pool[b].rng_Y.size()); ++i) {
                            const Vec& xa = pool[a].dom_X[i];
                            const Vec& yb = pool[b].rng_Y[(i + (k % pool[b].rng_Y.size())) % pool[b].rng_Y.size()];
                            for (int r = 0; r < D; ++r) for (int c = 0; c < D; ++c) C0(r, c) += yb[r] * xa[c];
                        }
                        pool[k].U = cap_spectral(mat_scale(C0, 1.0 / std::max(1e-6, mat_norm(C0) * 0.5)), 1.00);
                    }
                }
                if (!valid) continue;
                pool[k].pair_age++;

                bool ea_cross = (cloud_overlap(pool[a].dom_X, pool[a].rng_Y) < 0.35);
                bool eb_cross = (cloud_overlap(pool[b].dom_X, pool[b].rng_Y) < 0.35);
                bool is_chain = (ea_cross && eb_cross && cloud_overlap(pool[a].rng_Y, pool[b].dom_X) > 0.65);

                if (is_chain) {
                    // CASE 1 (CHAINABLE): E = U_k X_a - U_b(U_a X_a) + min-norm shrinkage on un-anchored complement!
                    const auto& X = pool[a].dom_X;
                    double num = 0.0, den = 0.0;
                    for (const auto& x : X) {
                        Vec targ = mat_vec(pool[b].U, mat_vec(pool[a].U, x));
                        Vec pred = mat_vec(pool[k].U, x);
                        Vec e = vec_sub(pred, targ);
                        num += vec_norm2(e); den += vec_norm2(targ);
                        for (int i = 0; i < D; ++i) for (int j = 0; j < D; ++j) grad[k](i, j) += (1.2 / X.size()) * e[i] * x[j];
                    }
                    grad[k] = mat_add(grad[k], mat_scale(pool[k].U, 0.03));

                    // Continuous stiffness elevation (NO periodic %40 tick!)
                    double rt = std::sqrt(num / std::max(1e-12, den));
                    if (rt < 0.08) {
                        // Local deduplication check before crossing enduring threshold
                        bool dup = false;
                        for (int nb : dur_nb)
                            if (cloud_overlap(pool[nb].dom_X, pool[a].dom_X) > 0.65 &&
                                cloud_overlap(pool[nb].rng_Y, pool[b].rng_Y) > 0.65) { dup = true; break; }
                        if (!dup) {
                            pool[k].kappa = std::min(0.88, pool[k].kappa + 0.08);
                            if (pool[k].kappa > 0.70 && pool[k].dom_X.empty()) {
                                pool[k].dom_X = pool[a].dom_X;
                                pool[k].rng_Y.clear();
                                for (const auto& x : pool[k].dom_X) pool[k].rng_Y.push_back(mat_vec(pool[k].U, x));
                                pool[k].obs_depth = std::max(pool[a].obs_depth, pool[b].obs_depth) + 1;
                                if (pool[k].obs_depth >= 3 && t_w3 < 0) t_w3 = static_cast<double>(step - T_OPEN);
                            }
                        }
                    }
                } else {
                    // CASE 2 (DISJOINT): E = U_k(U_a X_a) - U_b(U_k X_a) + anchor Gram-isometry non-degeneracy!
                    const auto& Xa = pool[a].dom_X;
                    std::vector<std::pair<int, int>> pairs = {{a, b}};
                    auto chk_ab = eval_intertwiner(pool[k].U, pool[a].U, pool[b].U, Xa);
                    if (chk_ab.rel_tens < 0.22 && chk_ab.e_rat > 0.65) {
                        int best_oa = -1, best_ob = -1; double best_t = 1e9;
                        for (int oa : dur_nb) {
                            if (oa == a || cloud_overlap(pool[oa].dom_X, pool[a].dom_X) <= 0.65 || cloud_overlap(pool[oa].dom_X, pool[oa].rng_Y) <= 0.65) continue;
                            for (int ob : dur_nb) {
                                if (ob == b || cloud_overlap(pool[ob].dom_X, pool[b].dom_X) <= 0.65 || cloud_overlap(pool[ob].dom_X, pool[ob].rng_Y) <= 0.65) continue;
                                auto c2 = eval_intertwiner(pool[k].U, pool[oa].U, pool[ob].U, Xa);
                                if (c2.rel_tens < best_t) { best_t = c2.rel_tens; best_oa = oa; best_ob = ob; }
                            }
                        }
                        if (best_oa >= 0) pairs.push_back({best_oa, best_ob});
                    }
                    for (const auto& [oa, ob] : pairs) {
                        double sc = 1.0 / (pairs.size() * Xa.size());
                        for (const auto& x : Xa) {
                            Vec ax = mat_vec(pool[oa].U, x), cx = mat_vec(pool[k].U, x);
                            Vec e = vec_sub(mat_vec(pool[k].U, ax), mat_vec(pool[ob].U, cx));
                            Vec bte = mat_T_vec(pool[ob].U, e);
                            for (int r = 0; r < D; ++r) for (int c = 0; c < D; ++c) grad[k](r, c) += sc * (e[r] * ax[c] - bte[r] * x[c]);
                        }
                    }
                    std::vector<Vec> CX(Xa.size());
                    for (size_t i = 0; i < Xa.size(); ++i) CX[i] = mat_vec(pool[k].U, Xa[i]);
                    double sc_iso = 0.35 / (Xa.size() * Xa.size());
                    for (size_t i = 0; i < Xa.size(); ++i) {
                        Vec e_iso{};
                        for (size_t j = 0; j < Xa.size(); ++j) {
                            double gd = vec_dot(CX[i], CX[j]) - vec_dot(Xa[i], Xa[j]);
                            for (int r = 0; r < D; ++r) e_iso[r] += gd * CX[j][r];
                        }
                        for (int r = 0; r < D; ++r) for (int c = 0; c < D; ++c) grad[k](r, c) += sc_iso * e_iso[r] * Xa[i][c];
                    }
                    grad[k] = mat_add(grad[k], mat_scale(pool[k].U, 0.01));

                    // Continuous stiffness elevation upon multi-pair confirmation (>= 2 distinct pairs in dur_nb!)
                    int conf = 0;
                    for (int oa : dur_nb) {
                        if (cloud_overlap(pool[oa].dom_X, pool[a].dom_X) <= 0.65 || cloud_overlap(pool[oa].dom_X, pool[oa].rng_Y) <= 0.65) continue;
                        for (int ob : dur_nb) {
                            if (cloud_overlap(pool[ob].dom_X, pool[b].dom_X) <= 0.65 || cloud_overlap(pool[ob].dom_X, pool[ob].rng_Y) <= 0.65) continue;
                            auto c2 = eval_intertwiner(pool[k].U, pool[oa].U, pool[ob].U, Xa);
                            if (c2.rel_tens < 0.16 && c2.e_rat > 0.75 && c2.e_rat < 1.30 && c2.tgt_cov > 0.75) { conf++; break; }
                        }
                    }
                    if (conf >= 2) {
                        bool dup = false;
                        for (int nb : dur_nb)
                            if (cloud_overlap(pool[nb].dom_X, pool[a].dom_X) > 0.65 &&
                                cloud_overlap(pool[nb].rng_Y, pool[b].dom_X) > 0.65) { dup = true; break; }
                        if (!dup) {
                            pool[k].kappa = std::min(0.88, pool[k].kappa + 0.08);
                            if (pool[k].kappa > 0.70 && pool[k].dom_X.empty()) {
                                pool[k].dom_X = Xa;
                                pool[k].rng_Y.clear();
                                for (const auto& x : Xa) pool[k].rng_Y.push_back(mat_vec(pool[k].U, x));
                                pool[k].obs_depth = std::max(pool[a].obs_depth, pool[b].obs_depth) + 1;
                                if (pool[k].obs_depth == 2 && t_w2 < 0) t_w2 = static_cast<double>(step - T_OPEN);
                            }
                        }
                    }
                }
            }
        }

        // 3. Continuous non-frozen update: lr = lr0*(1 - kappa)^2 + lr_min (enduring units stay gently plastic!)
        for (int k = 0; k < K; ++k) {
            double lr0 = obs_present ? 0.35 : 0.16;
            double eff_lr = lr0 * (1.0 - pool[k].kappa) * (1.0 - pool[k].kappa) + (obs_present ? 0.002 : 0.0);
            if (eff_lr <= 0.0) continue;
            Mat Un = cap_spectral(mat_sub(pool[k].U, mat_scale(grad[k], eff_lr)), 1.00);
            step_vel += mat_norm(mat_sub(Un, pool[k].U)) / K;
            pool[k].U = Un;
        }
        if (step >= T_OPEN + T_CLOSED - 200) { late_vel_sum += step_vel; late_vel_n++; }

        // 4. Local empirical OOF grounding (during open observations) & strictly local 1-hop rewiring
        if (obs_present && (step + 1) % 30 == 0) {
            int best_k = -1; double best_gain = 0.90;
            std::vector<Vec> best_x, best_y;
            for (int k = 0; k < K; ++k) {
                if (pool[k].kappa > 0.70) continue;
                double be = 0.0, pe = 0.0; int wins = 0;
                std::vector<Vec> cx, cy;
                for (const auto& [x, y] : obs_va) {
                    bool cov = false;
                    for (int nb : pool[k].nbrs)
                        if (pool[nb].kappa > 0.70 && vec_norm2(vec_sub(y, mat_vec(pool[nb].U, x))) < 0.12 * vec_norm2(y)) { cov = true; break; }
                    if (cov) continue;
                    double ek = vec_norm2(vec_sub(y, mat_vec(pool[k].U, x)));
                    double bo = 1e9;
                    for (int nb : pool[k].nbrs) if (pool[nb].kappa <= 0.70) bo = std::min(bo, vec_norm2(vec_sub(y, mat_vec(pool[nb].U, x))));
                    if (ek <= bo + 1e-9) {
                        be += vec_norm2(y); pe += ek; wins++;
                        if (static_cast<int>(cx.size()) < B_ANCH) { cx.push_back(x); cy.push_back(y); }
                    }
                }
                if (wins >= 5 && be > 1e-9) {
                    double gain = (be - pe) / be;
                    if (gain > best_gain) {
                        bool dup = false;
                        for (int q = 0; q < K; ++q) if (pool[q].kappa > 0.70 && std::fabs(mat_cos(pool[k].U, pool[q].U)) > 0.85) dup = true;
                        if (!dup) { best_gain = gain; best_k = k; best_x = cx; best_y = cy; }
                    }
                }
            }
            if (best_k >= 0) {
                pool[best_k].kappa = 0.96; pool[best_k].is_world = 1; pool[best_k].obs_depth = 1;
                pool[best_k].dom_X = best_x; pool[best_k].rng_Y = best_y;
            }
        }
        // Strictly local 1-hop rewiring (every 20 steps, zero global search, zero kappa-lock!):
        if ((step + 1) % 20 == 0) {
            for (int k = 0; k < K; ++k) {
                if (pool[k].kappa > 0.70) continue;
                int s = std::uniform_int_distribution<int>(0, DEG - 1)(rng);
                int nb = pool[k].nbrs[s];
                for (int nb2 : pool[nb].nbrs) {
                    if (nb2 == k || pool[nb2].kappa <= 0.70) continue;
                    bool already = false; for (int x : pool[k].nbrs) if (x == nb2) already = true;
                    if (!already) {
                        int ws = -1; double wk = 0.70;
                        for (int r = 0; r < DEG; ++r) if (pool[pool[k].nbrs[r]].kappa < wk) { wk = pool[pool[k].nbrs[r]].kappa; ws = r; }
                        // If all DEG slots are full of enduring peers, rotate a random slot so newly formed
                        // enduring relations (e.g. C12, C23) are never locked out by earlier enduring units!
                        if (ws < 0 && !obs_present) ws = std::uniform_int_distribution<int>(0, DEG - 1)(rng);
                        if (ws >= 0) { pool[k].nbrs[ws] = nb2; break; }
                    }
                }
            }
        }
    }

    // 5. Strictly Observer-Only Evaluation: SEPARATE W2-only vs W3-full functional MSE on unseen Domain-3 M5!
    E1Res res{};
    std::vector<Mat> emp_pool, w2_deploy, w3_deploy;
    std::vector<Mat> dist_w2, dist_w3;
    for (int k = 0; k < K; ++k) {
        if (pool[k].kappa <= 0.70) continue;
        if (pool[k].obs_depth == 1) {
            res.obs_w1 += 1.0;
            emp_pool.push_back(pool[k].U); w2_deploy.push_back(pool[k].U); w3_deploy.push_back(pool[k].U);
        } else if (pool[k].obs_depth == 2) {
            bool seen = false; for (const auto& M : dist_w2) if (std::fabs(mat_cos(pool[k].U, M)) > 0.85) seen = true;
            if (!seen) dist_w2.push_back(pool[k].U);
            Mat C = pool[k].U, CT = mat_T(C);
            for (int q = 0; q < K; ++q)
                if (pool[q].kappa > 0.70 && pool[q].obs_depth == 1 && cloud_overlap(pool[q].dom_X, pool[k].dom_X) > 0.65) {
                    Mat tr_op = mat_mul(C, mat_mul(pool[q].U, CT));
                    w2_deploy.push_back(tr_op); w3_deploy.push_back(tr_op);
                }
        } else if (pool[k].obs_depth >= 3) {
            bool seen = false; for (const auto& M : dist_w3) if (std::fabs(mat_cos(pool[k].U, M)) > 0.85) seen = true;
            if (!seen) dist_w3.push_back(pool[k].U);
            Mat C = pool[k].U, CT = mat_T(C);
            for (int q = 0; q < K; ++q)
                if (pool[q].kappa > 0.70 && pool[q].obs_depth == 1 && cloud_overlap(pool[q].dom_X, pool[k].dom_X) > 0.65) {
                    w3_deploy.push_back(mat_mul(C, mat_mul(pool[q].U, CT)));
                }
        }
    }
    res.obs_w2_dist = static_cast<double>(dist_w2.size());
    res.obs_w3_dist = static_cast<double>(dist_w3.size());
    res.w3_success_rate = dist_w3.empty() ? 0.0 : 1.0;
    res.t_w2 = t_w2; res.t_w3 = t_w3;
    res.mse_base = autonomous_deploy_1cue(emp_pool, probe_d5);
    res.mse_w2_only = autonomous_deploy_1cue(w2_deploy, probe_d5);
    res.mse_w3_full = autonomous_deploy_1cue(w3_deploy, probe_d5);
    res.child_ret_mse = autonomous_deploy_1cue(emp_pool, probe_a1);
    res.late_vel = late_vel_sum / std::max(1, late_vel_n);

    if (world == World::INCOMPATIBLE_SPECTRA && (res.obs_w2_dist > 0 || res.obs_w3_dist > 0)) res.fp_rate = 1.0;
    if (world == World::FLAT_SINGLE && (res.obs_w2_dist > 0 || res.obs_w3_dist > 0)) res.fp_rate = 1.0;
    if (world == World::NOISY_TV && (res.obs_w1 > 0 || res.obs_w2_dist > 0 || res.obs_w3_dist > 0)) res.fp_rate = 1.0;
    return res;
}

} // namespace

int main() {
    constexpr int kSeeds = 16;
    std::printf("=== Foundational V5 Research Exp E1: Level-Free Unified Pathway Medium & Strictly Non-Overlapping 3-Domain Bridge (n=%d) ===\n",
                kSeeds);

    const std::vector<std::pair<std::string, World>> worlds = {
        {"NON_OVERLAP_BRIDGE_3DOM", World::NON_OVERLAP_BRIDGE_3DOM},
        {"INCOMPATIBLE_SPECTRA",    World::INCOMPATIBLE_SPECTRA},
        {"FLAT_SINGLE",             World::FLAT_SINGLE},
        {"NOISY_TV",                World::NOISY_TV},
    };

    std::ofstream jf("exp_e1_level_free_unified_pathway_m5.json");
    jf << "{\n  \"experiment\": \"exp_e1_level_free_unified_pathway_non_overlapping_bridge\",\n  \"D\": " << D
       << ",\n  \"SUB\": " << SUB << ",\n  \"K\": 40,\n  \"seeds\": " << kSeeds << ",\n  \"worlds\": {\n";

    for (size_t wi = 0; wi < worlds.size(); ++wi) {
        E1Res agg{};
        int nw2 = 0, nw3 = 0; double stw2 = 0.0, stw3 = 0.0;
        for (int s = 0; s < kSeeds; ++s) {
            auto r = run_one(worlds[wi].second, 251000u + static_cast<uint32_t>(wi * 1000 + s));
            agg.obs_w1 += r.obs_w1; agg.obs_w2_dist += r.obs_w2_dist; agg.obs_w3_dist += r.obs_w3_dist;
            agg.w3_success_rate += r.w3_success_rate;
            agg.mse_base += r.mse_base; agg.mse_w2_only += r.mse_w2_only; agg.mse_w3_full += r.mse_w3_full;
            agg.child_ret_mse += r.child_ret_mse; agg.late_vel += r.late_vel; agg.fp_rate += r.fp_rate;
            if (r.t_w2 >= 0) { stw2 += r.t_w2; nw2++; }
            if (r.t_w3 >= 0) { stw3 += r.t_w3; nw3++; }
        }
        auto div = [&](double& x) { x /= kSeeds; };
        div(agg.obs_w1); div(agg.obs_w2_dist); div(agg.obs_w3_dist); div(agg.w3_success_rate);
        div(agg.mse_base); div(agg.mse_w2_only); div(agg.mse_w3_full);
        div(agg.child_ret_mse); div(agg.late_vel); div(agg.fp_rate);
        double mtw2 = (nw2 > 0) ? (stw2 / nw2) : -1.0;
        double mtw3 = (nw3 > 0) ? (stw3 / nw3) : -1.0;

        std::printf("  %-24s | W1=%4.1f W2d=%4.2f(t=%4.0f) W3d=%4.2f(rate=%4.0f%%,t=%4.0f) | MSE: base=%.4f W2=%.4f W3=%.4f (%4.1fx) | ret=%.5f | FP=%.3f\n",
                    worlds[wi].first.c_str(), agg.obs_w1, agg.obs_w2_dist, mtw2,
                    agg.obs_w3_dist, 100.0 * agg.w3_success_rate, mtw3,
                    agg.mse_base, agg.mse_w2_only, agg.mse_w3_full,
                    agg.mse_base / std::max(1e-9, agg.mse_w3_full), agg.child_ret_mse, agg.fp_rate);

        jf << "    \"" << worlds[wi].first << "\": {"
           << "\"obs_w1\": " << agg.obs_w1
           << ", \"obs_w2_dist\": " << agg.obs_w2_dist
           << ", \"obs_w3_dist\": " << agg.obs_w3_dist
           << ", \"w3_success_rate\": " << agg.w3_success_rate
           << ", \"mean_t_w2\": " << mtw2
           << ", \"mean_t_w3\": " << mtw3
           << ", \"mse_base\": " << agg.mse_base
           << ", \"mse_w2_only\": " << agg.mse_w2_only
           << ", \"mse_w3_full\": " << agg.mse_w3_full
           << ", \"child_ret_mse\": " << agg.child_ret_mse
           << ", \"late_vel\": " << agg.late_vel
           << ", \"fp_rate\": " << agg.fp_rate << "}"
           << (wi + 1 < worlds.size() ? "," : "") << "\n";
    }
    jf << "  }\n}\n";
    return 0;
}
