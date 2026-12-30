// Foundational V5 Research — Experiment D1:
// Minimal Coexisting Unscheduled Pathway-Tension Medium (E = PX - QX)
//
// Directly tests Valentyn's core scientific question & eliminates EVERY C1/C2 source-review caveat:
//   1. ZERO supplied domain pairs, ZERO domain labels, ZERO external wave schedules (NO `if (step >= ...)`!).
//   2. 100% Representation-Invariant: each domain's operators are generated under INDEPENDENT hidden
//      random basis rotations R_1, R_2, R_3 in O(4) and acquired strictly from a single shuffled stream
//      of raw unlabeled vector transitions (x, y) in R^12 (three 4D subspaces)!
//   3. ALL four worlds (UNLABELED_3DOMAIN, INCOMPATIBLE_SPECTRA, FLAT_SINGLE, NOISY_TV) execute the
//      EXACT SAME unified dynamical loop (ZERO early returns!).
//   4. ONE unified pathway-tension primitive E = PX - QX drives:
//        - Wave 1 (Empirical): local top-m competitive grounding (O(1) in K, curing B5's 1/K softmax trap!)
//        - Wave 2 (Autocatalytic Relational, emerges ONLY after Wave 1 produces enduring units!):
//            local free units autonomously discover non-degenerate intertwiners C12 (Domain 1 -> 2) and
//            C23 (Domain 2 -> 3) from grounded anchor sets X_a, X_b via E = C(A X) - B(C X) + anchor
//            Gram-isometry non-degeneracy, consolidating ONLY when confirmed across >= 2 distinct
//            operator pairs (resolving centralizer ambiguity autonomously, is_world_grounded = 0!).
//        - Wave 3 (Autocatalytic Meta-Relational, emerges ONLY because Wave 2 consolidated C12 & C23!):
//            free units seeing enduring relations C12 and C23 spontaneously compose transitive bridge
//            C13 = C23 o C12 (E = U X - C23(C12 X)) and transfer unseen A3 -> D3_hat in Domain 3!
//   5. Causal Ablation: FULL_COEXISTING vs NO_W2_CONSOL (proving Wave 3 occurs *because* Wave 2 occurred!)
//   6. Strictly Observer-Only Trajectory Diagnostics: wave onset times t_W1 < t_W2 < t_W3, autonomous
//      1-cue read-only unseen D3 MSE, childhood retention MSE, and late-silence velocity (earned quiet!).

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

constexpr int D = 12;      // Ambient experiential space R^12
constexpr int SUB = 4;     // 4D active subspace per domain (3 mutually orthogonal/skew subspaces in R^12)
constexpr int DD = D * D;
constexpr int B_ANCH = 12; // Grounded experiential anchors stored per enduring unit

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
Vec mat_vec(const Mat& A, const Vec& x) {
    Vec y{};
    for (int i = 0; i < D; ++i) {
        double s = 0.0;
        for (int j = 0; j < D; ++j) s += A(i, j) * x[j];
        y[i] = s;
    }
    return y;
}
Vec mat_T_vec(const Mat& A, const Vec& e) {
    Vec y{};
    for (int i = 0; i < D; ++i) {
        double ei = e[i];
        for (int j = 0; j < D; ++j) y[j] += A(i, j) * ei;
    }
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

// Generate a random D x D orthogonal matrix (proper Gram-Schmidt, no in-loop scaling bug!)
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
    for (int i = 0; i < SUB; ++i)
        for (int k = 0; k < SUB; ++k)
            for (int j = 0; j < SUB; ++j) C[i * SUB + j] += A[i * SUB + k] * B[k * SUB + j];
    return C;
}
std::array<double, SUB * SUB> sub_T(const std::array<double, SUB * SUB>& A) {
    std::array<double, SUB * SUB> T{};
    for (int i = 0; i < SUB; ++i) for (int j = 0; j < SUB; ++j) T[i * SUB + j] = A[j * SUB + i];
    return T;
}

// Embed a SUB x SUB matrix M into columns [col0 .. col0+SUB) of an orthogonal frame Q_frame in R^12:
//   Op = Q_sub * M * Q_sub^T (representation-invariant: internal M is conjugated by independent hidden R_dom!)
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

// Spectral norm cap (exact power/Jacobi cap at sigma <= 1.00 — decoupled norm-preserving geometry!)
Mat cap_spectral(const Mat& A, double cap = 1.00) {
    // 12-step power iteration for top singular value (fast & exact for 12x12)
    Vec v{}; v[0] = 1.0;
    double sig = 0.0;
    for (int it = 0; it < 12; ++it) {
        Vec u = mat_vec(A, v);
        double un = std::sqrt(std::max(1e-18, vec_norm2(u)));
        for (int i = 0; i < D; ++i) u[i] /= un;
        v = mat_T_vec(A, u);
        sig = std::sqrt(std::max(1e-18, vec_norm2(v)));
        for (int i = 0; i < D; ++i) v[i] /= sig;
    }
    return (sig <= cap) ? A : mat_scale(A, cap / sig);
}

// Local anchor subspace projector P_X (built strictly from a unit's own grounded experiential anchors X!)
// Used ONLY to check whether two units share the same experiential domain manifold (zero oracle labels!)
double anchor_subspace_overlap(const std::vector<Vec>& Xa, const std::vector<Vec>& Xb) {
    if (Xa.empty() || Xb.empty()) return 0.0;
    // Mean squared normalized inner product between anchor clouds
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

// Matrix-free vector-action pathway tension evaluation for candidate intertwiner C:
//   rel_tens = ||C(A X) - B(C X)|| / sqrt(0.5*(||CAX||^2 + ||BCX||^2))
//   e_rat    = ||C X|| / ||X||
//   tgt_cov  = ||B(C X)|| / ||C X||  (checks C X actually lands in B's active manifold, NOT orthogonal nullspace!)
struct PathCheck { double rel_tens; double e_rat; double tgt_cov; };
PathCheck eval_intertwiner_path(const Mat& C, const Mat& A, const Mat& B, const std::vector<Vec>& X) {
    double num = 0.0, den = 0.0, cx2 = 0.0, x2 = 0.0, bcx2 = 0.0;
    for (const auto& x : X) {
        Vec ax = mat_vec(A, x);
        Vec cx = mat_vec(C, x);
        Vec cax = mat_vec(C, ax);
        Vec bcx = mat_vec(B, cx);
        num += vec_norm2(vec_sub(cax, bcx));
        den += vec_norm2(cax) + vec_norm2(bcx);
        cx2 += vec_norm2(cx);
        x2  += vec_norm2(x);
        bcx2 += vec_norm2(bcx);
    }
    return {
        std::sqrt(num / std::max(1e-12, 0.5 * den)),
        std::sqrt(cx2 / std::max(1e-12, x2)),
        std::sqrt(bcx2 / std::max(1e-12, cx2))
    };
}

double autonomous_deploy_1cue(const std::vector<Mat>& pool,
                              const std::vector<std::pair<Vec, Vec>>& probe) {
    if (pool.empty()) {
        double m = 0.0;
        for (size_t i = 1; i < probe.size(); ++i) m += vec_norm2(probe[i].second) / D;
        return m / (probe.size() - 1);
    }
    const auto& cue = probe[0];
    std::vector<double> w(pool.size(), 0.0), er(pool.size(), 0.0);
    double me = 1e9;
    for (size_t i = 0; i < pool.size(); ++i) {
        er[i] = vec_norm2(vec_sub(cue.second, mat_vec(pool[i], cue.first)));
        me = std::min(me, er[i]);
    }
    double ws = 0.0;
    for (size_t i = 0; i < pool.size(); ++i) { w[i] = std::exp(-25.0 * (er[i] - me)); ws += w[i]; }
    for (size_t i = 0; i < pool.size(); ++i) w[i] /= std::max(1e-12, ws);
    double mse = 0.0;
    for (size_t t = 1; t < probe.size(); ++t) {
        Vec yhat{};
        for (size_t i = 0; i < pool.size(); ++i) {
            Vec pi = mat_vec(pool[i], probe[t].first);
            for (int d = 0; d < D; ++d) yhat[d] += w[i] * pi[d];
        }
        mse += vec_norm2(vec_sub(probe[t].second, yhat)) / D;
    }
    return mse / (probe.size() - 1);
}

enum class World { UNLABELED_3DOMAIN, INCOMPATIBLE_SPECTRA, FLAT_SINGLE, NOISY_TV };
enum class Arm   { FULL_COEXISTING_D1, NO_W2_CONSOL_ABLATION };

struct D1Res {
    double w1_emp_units = 0.0;
    double w2_rel_units = 0.0;
    double w3_meta_units = 0.0;
    double t_w1 = 0.0;
    double t_w2 = 0.0;
    double t_w3 = 0.0;
    double w3_d3_auto_mse = 0.0;
    double w3_base_mse = 0.0;
    double child_ret_mse = 0.0;
    double late_vel = 0.0;
    double fp_rate = 0.0;
};

D1Res run_one(World world, Arm arm, uint32_t seed) {
    std::mt19937 rng(seed);
    constexpr double kNoise = 0.015;

    // 1. Construct 3 completely independent, basis-scrambled 4D domains in R^12!
    Mat Q_frame = rand_orth_D(rng);
    auto M1 = rand_orth_sub(rng), M2 = rand_orth_sub(rng), M3 = rand_orth_sub(rng);
    // Independent hidden basis rotations R1, R2, R3 in O(4) -> NO shared coordinate ordering!
    auto R1 = rand_orth_sub(rng), R2 = rand_orth_sub(rng), R3 = rand_orth_sub(rng);
    auto conj = [](const std::array<double, SUB * SUB>& R, const std::array<double, SUB * SUB>& M) {
        return sub_mul(R, sub_mul(M, sub_T(R)));
    };

    Mat A1 = embed_subspace_op(Q_frame, 0, conj(R1, M1));
    Mat A2 = embed_subspace_op(Q_frame, 0, conj(R1, M2));
    Mat A3 = embed_subspace_op(Q_frame, 0, conj(R1, M3));

    Mat B1, B2, D1_op, D2_op, D3_true;
    if (world == World::UNLABELED_3DOMAIN) {
        B1    = embed_subspace_op(Q_frame, 4, conj(R2, M1));
        B2    = embed_subspace_op(Q_frame, 4, conj(R2, M2));
        D1_op = embed_subspace_op(Q_frame, 8, conj(R3, M1));
        D2_op = embed_subspace_op(Q_frame, 8, conj(R3, M2));
        D3_true = embed_subspace_op(Q_frame, 8, conj(R3, M3));
    } else {
        // Incompatible distinct spectra across domains 2 and 3
        std::array<double, SUB * SUB> S1{}, S2{}, T1{}, T2{};
        for (int i = 0; i < SUB; ++i) {
            S1[i * SUB + i] = 0.25 + 0.15 * i; S2[i * SUB + i] = (i % 2 == 0) ? 0.35 : -0.65;
            T1[i * SUB + i] = (i < 2) ? 0.85 : 0.15; T2[i * SUB + i] = -0.2 - 0.18 * i;
        }
        B1    = embed_subspace_op(Q_frame, 4, conj(R2, S1));
        B2    = embed_subspace_op(Q_frame, 4, conj(R2, S2));
        D1_op = embed_subspace_op(Q_frame, 8, conj(R3, T1));
        D2_op = embed_subspace_op(Q_frame, 8, conj(R3, T2));
        D3_true = embed_subspace_op(Q_frame, 8, conj(R3, M3));
    }

    auto sample_in_dom = [&](int col0) {
        std::normal_distribution<double> nd(0.0, 0.9);
        Vec x{};
        for (int c = 0; c < SUB; ++c) {
            double z = nd(rng);
            for (int i = 0; i < D; ++i) x[i] += Q_frame(i, col0 + c) * z;
        }
        return x;
    };
    auto rand_noise_vec = [&](double sd) {
        std::normal_distribution<double> nd(0.0, sd);
        Vec v{}; for (int i = 0; i < D; ++i) v[i] = nd(rng); return v;
    };

    // Single SHUFFLED unlabeled childhood stream (ZERO domain labels!)
    std::vector<std::pair<Vec, Vec>> obs_tr, obs_va;
    auto add_op = [&](const Mat& Op, int col0) {
        for (int i = 0; i < 42; ++i) {
            Vec x = sample_in_dom(col0);
            Vec y = vec_add(mat_vec(Op, x), rand_noise_vec(kNoise));
            if (i >= 28) obs_va.push_back({x, y}); else obs_tr.push_back({x, y});
        }
    };
    if (world == World::UNLABELED_3DOMAIN || world == World::INCOMPATIBLE_SPECTRA) {
        add_op(A1, 0); add_op(A2, 0); add_op(A3, 0);
        add_op(B1, 4); add_op(B2, 4);
        add_op(D1_op, 8); add_op(D2_op, 8);
    } else if (world == World::FLAT_SINGLE) {
        add_op(A1, 0);
    } else {
        for (int i = 0; i < 84; ++i) {
            Vec x = rand_noise_vec(0.6), y = rand_noise_vec(0.6);
            if (i >= 56) obs_va.push_back({x, y}); else obs_tr.push_back({x, y});
        }
    }
    std::shuffle(obs_tr.begin(), obs_tr.end(), rng);
    std::shuffle(obs_va.begin(), obs_va.end(), rng);

    // Read-only probes for strictly unseen D3 and childhood A1 retention
    std::vector<std::pair<Vec, Vec>> probe_d3, probe_a1;
    for (int i = 0; i < 25; ++i) {
        Vec x3 = sample_in_dom(8); probe_d3.push_back({x3, mat_vec(D3_true, x3)});
        Vec x1 = sample_in_dom(0); probe_a1.push_back({x1, mat_vec(A1, x1)});
    }

    // 2. Minimal Coexisting Undifferentiated Medium (K=32 units, bounded deg=6 local graph, ZERO wave schedule!)
    constexpr int K = 32;
    constexpr int DEG = 8;
    struct Unit {
        Mat U{};
        double kappa = 0.0;        // continuous inertial stiffness [0, 1]
        int is_world = 0;          // 1 = empirically grounded, 0 = endogenous relation/hypothesis
        int role_obs = 0;          // STRICTLY OBSERVER-ONLY tag: 1=emp, 2=rel(W2), 3=meta(W3)
        int src_pair_a = -1, src_pair_b = -1; // local endpoints of an active relational pathway
        int pair_age = 0;                     // steps spent on current pair (drops incompatible pair naturally!)
        std::vector<Vec> anchors;  // unit's own grounded experiential anchors (for empirical units)
        std::array<int, DEG> nbrs{};
    };
    std::vector<Unit> pool(K);
    std::normal_distribution<double> nd_init(0.0, 0.12);
    for (int k = 0; k < K; ++k) {
        for (int i = 0; i < DD; ++i) pool[k].U.a[i] = nd_init(rng);
        pool[k].nbrs = {(k + 1) % K, (k + K - 1) % K, (k + 4) % K, (k + K - 4) % K,
                        (k + 9) % K, (k + K - 9) % K, (k + 13) % K, (k + K - 13) % K};
    }

    const bool allow_w2_consol = (arm == Arm::FULL_COEXISTING_D1);
    constexpr int T_OPEN = 320;   // Childhood sensory exposure (unlabeled stream)
    constexpr int T_CLOSED = 1200;// Strictly closed silence (ZERO external observations!)
    double t_w1 = -1.0, t_w2 = -1.0, t_w3 = -1.0;
    double late_vel_sum = 0.0; int late_vel_n = 0;

    // Unified continuous developmental loop (NO `if (step >= wave_t)` schedule — waves emerge ONLY from acquired state!)
    for (int step = 0; step < T_OPEN + T_CLOSED; ++step) {
        const bool obs_present = (step < T_OPEN);
        std::vector<Mat> grad(K, mat_zero());
        double step_vel = 0.0;

        // A. Empirical pathway tension E = U_k X - Y (present ONLY while external observations arrive;
        //    strictly LOCAL top-m=4 sparse competition — O(1)-invariant in K, curing B5's 1/K trap!)
        if (obs_present) {
            std::vector<double> w_sum(K, 0.0);
            for (const auto& [x, y] : obs_tr) {
                // Find top-4 closest units (sparse local competition!)
                std::array<std::pair<double, int>, 4> top4;
                top4.fill({1e9, -1});
                for (int k = 0; k < K; ++k) {
                    double e = vec_norm2(vec_sub(y, mat_vec(pool[k].U, x)));
                    if (e < top4[3].first) {
                        top4[3] = {e, k};
                        for (int j = 3; j > 0 && top4[j].first < top4[j - 1].first; --j) std::swap(top4[j], top4[j - 1]);
                    }
                }
                double me = top4[0].first, ws = 0.0;
                std::array<double, 4> w{};
                for (int j = 0; j < 4; ++j) { w[j] = std::exp(-8.0 * (top4[j].first - me)); ws += w[j]; }
                for (int j = 0; j < 4; ++j) {
                    int k = top4[j].second;
                    if (pool[k].kappa > 0.70) continue;
                    double wk = w[j] / std::max(1e-12, ws);
                    w_sum[k] += wk;
                    Vec r = vec_sub(mat_vec(pool[k].U, x), y);
                    for (int i = 0; i < D; ++i)
                        for (int c = 0; c < D; ++c)
                            grad[k](i, c) += wk * r[i] * x[c];
                }
            }
            for (int k = 0; k < K; ++k)
                if (w_sum[k] > 1e-6) grad[k] = mat_scale(grad[k], 1.0 / std::max(4.0, w_sum[k]));
        }

        // B. Endogenous pathway tension E = PX - QX (ALWAYS active whenever a free unit's local neighborhood
        //    already contains enduring units! Zero external schedule!)
        for (int k = 0; k < K; ++k) {
            if (pool[k].kappa > 0.70) continue;
            // Gather local enduring empirical units & local enduring relational units
            std::vector<int> emp_nb, rel_nb;
            for (int nb : pool[k].nbrs) {
                if (pool[nb].kappa > 0.70) {
                    if (pool[nb].is_world) emp_nb.push_back(nb);
                    else rel_nb.push_back(nb);
                }
            }

            // B1. Wave-3 Meta-Relational Pathway (emerges ONLY when >= 2 enduring relational units exist locally!):
            //     If rel r1 maps Dom A -> Dom B and rel r2 maps Dom B -> Dom C (checked purely via anchor overlap!),
            //     free unit k minimizes E = U_k X_A - U_{r2}(U_{r1} X_A) (transitive relation)
            //     OR transfers an unpaired empirical op A3 across C13: E = U_k (C13 X_A) - C13 (A3 X_A)!
            bool did_meta = false;
            if (rel_nb.size() >= 1u && !emp_nb.empty()) {
                // Check for transitive chain r1 -> r2 (r1's target anchors overlap r2's source anchors!)
                for (int r1 : rel_nb) {
                    for (int r2 : rel_nb) {
                        if (r1 == r2) continue;
                        int a1 = pool[r1].src_pair_a, b1 = pool[r1].src_pair_b;
                        int a2 = pool[r2].src_pair_a, b2 = pool[r2].src_pair_b;
                        if (a1 < 0 || b1 < 0 || a2 < 0 || b2 < 0) continue;
                        if (anchor_subspace_overlap(pool[b1].anchors, pool[a2].anchors) > 0.65 &&
                            anchor_subspace_overlap(pool[a1].anchors, pool[b2].anchors) < 0.35) {
                            // Check if this transitive bridge C13 = C23 o C12 already exists in nbrs[k]
                            bool exists = false;
                            for (int nb : pool[k].nbrs)
                                if (pool[nb].kappa > 0.70 && !pool[nb].is_world &&
                                    pool[nb].src_pair_a >= 0 && pool[nb].src_pair_b >= 0 &&
                                    anchor_subspace_overlap(pool[pool[nb].src_pair_a].anchors, pool[a1].anchors) > 0.65 &&
                                    anchor_subspace_overlap(pool[pool[nb].src_pair_b].anchors, pool[b2].anchors) > 0.65) {
                                    exists = true; break;
                                }
                            if (!exists) {
                                // Pathway tension: E = U_k X - U_{r2}(U_{r1} X) + gentle L2 minimum-norm on un-anchored complement!
                                const auto& X = pool[a1].anchors;
                                for (const auto& x : X) {
                                    Vec targ = mat_vec(pool[r2].U, mat_vec(pool[r1].U, x));
                                    Vec e = vec_sub(mat_vec(pool[k].U, x), targ);
                                    for (int i = 0; i < D; ++i)
                                        for (int j = 0; j < D; ++j)
                                            grad[k](i, j) += (1.2 / X.size()) * e[i] * x[j];
                                }
                                grad[k] = mat_add(grad[k], mat_scale(pool[k].U, 0.04));
                                pool[k].src_pair_a = a1; pool[k].src_pair_b = b2;
                                did_meta = true;
                                break;
                            }
                        }
                    }
                    if (did_meta) break;
                }
            }

            // B2. Wave-2 Relational Intertwiner Pathway (emerges ONLY when >= 2 enduring empirical units from
            //     distinct manifolds exist in nbrs[k]! No domain labels — distinctness detected purely via
            //     anchor_subspace_overlap(X_a, X_b) < 0.35!)
            if (!did_meta && !obs_present && emp_nb.size() >= 2u) {
                // Pick or keep an active local pair (a, b) from distinct anchor manifolds
                int a = pool[k].src_pair_a, b = pool[k].src_pair_b;
                bool valid_pair = (a >= 0 && b >= 0 && pool[a].kappa > 0.70 && pool[b].kappa > 0.70 &&
                                   pool[a].is_world && pool[b].is_world &&
                                   anchor_subspace_overlap(pool[a].anchors, pool[b].anchors) < 0.35);
                // If current pair stayed incompatible (rel_tens > 0.25) after 220 steps, drop it & try another local pair!
                if (valid_pair && pool[k].pair_age > 220) {
                    auto chk0 = eval_intertwiner_path(pool[k].U, pool[a].U, pool[b].U, pool[a].anchors);
                    if (chk0.rel_tens > 0.25) valid_pair = false;
                }
                if (!valid_pair) {
                    // Pick a random distinct-manifold pair in emp_nb not already bridged by an enduring neighbor
                    std::vector<std::pair<int, int>> cands;
                    for (int ea : emp_nb) {
                        for (int eb : emp_nb) {
                            if (ea == eb) continue;
                            if (anchor_subspace_overlap(pool[ea].anchors, pool[eb].anchors) >= 0.35) continue;
                            bool bridged = false;
                            for (int r : rel_nb) {
                                int ra = pool[r].src_pair_a, rb = pool[r].src_pair_b;
                                if (ra >= 0 && rb >= 0 &&
                                    anchor_subspace_overlap(pool[ra].anchors, pool[ea].anchors) > 0.65 &&
                                    anchor_subspace_overlap(pool[rb].anchors, pool[eb].anchors) > 0.65) {
                                    bridged = true; break;
                                }
                            }
                            if (!bridged) cands.push_back({ea, eb});
                        }
                    }
                    if (!cands.empty()) {
                        auto pick = cands[std::uniform_int_distribution<size_t>(0, cands.size() - 1)(rng)];
                        a = pick.first; b = pick.second; valid_pair = true;
                        pool[k].src_pair_a = a; pool[k].src_pair_b = b; pool[k].pair_age = 0;
                        // Random orthogonal initialization on the raw grounded anchor clouds X_a, X_b (ZERO basis leak!)
                        Mat C0 = mat_zero();
                        for (size_t i = 0; i < std::min(pool[a].anchors.size(), pool[b].anchors.size()); ++i) {
                            const Vec& xa = pool[a].anchors[i];
                            const Vec& xb = pool[b].anchors[(i + (k % pool[b].anchors.size())) % pool[b].anchors.size()];
                            for (int r = 0; r < D; ++r) for (int c = 0; c < D; ++c) C0(r, c) += xb[r] * xa[c];
                        }
                        pool[k].U = cap_spectral(mat_scale(C0, 1.0 / std::max(1e-6, mat_norm(C0) * 0.5)), 1.00);
                    }
                }
                if (valid_pair) {
                    pool[k].pair_age++;
                    const auto& Xa = pool[a].anchors;
                    // Emergent two-stage conjugacy (NO supplied pairings!):
                    // Always minimize tension on primary pair (a, b); once (a, b) is spectrally compatible
                    // (rel_tens < 0.22), ALSO couple to the best-fitting secondary pair (oa, ob) in nbrs[k]
                    // to resolve centralizer ambiguity autonomously!
                    std::vector<std::pair<int, int>> dom_pairs = {{a, b}};
                    auto chk_ab = eval_intertwiner_path(pool[k].U, pool[a].U, pool[b].U, Xa);
                    if (chk_ab.rel_tens < 0.22 && chk_ab.e_rat > 0.65) {
                        std::vector<int> domA, domB;
                        for (int e : emp_nb) {
                            if (e != a && anchor_subspace_overlap(pool[e].anchors, pool[a].anchors) > 0.65) domA.push_back(e);
                            if (e != b && anchor_subspace_overlap(pool[e].anchors, pool[b].anchors) > 0.65) domB.push_back(e);
                        }
                        int best_oa = -1, best_ob = -1; double best_t = 1e9;
                        for (int oa : domA)
                            for (int ob : domB) {
                                auto chk2 = eval_intertwiner_path(pool[k].U, pool[oa].U, pool[ob].U, Xa);
                                if (chk2.rel_tens < best_t) { best_t = chk2.rel_tens; best_oa = oa; best_ob = ob; }
                            }
                        if (best_oa >= 0) dom_pairs.push_back({best_oa, best_ob});
                    }
                    // 1. Pathway tension gradient: grad_C = E(AX)^T - B^T E X^T
                    for (const auto& [oa, ob] : dom_pairs) {
                        double sc = 1.0 / (dom_pairs.size() * Xa.size());
                        for (const auto& x : Xa) {
                            Vec ax = mat_vec(pool[oa].U, x);
                            Vec cx = mat_vec(pool[k].U, x);
                            Vec e = vec_sub(mat_vec(pool[k].U, ax), mat_vec(pool[ob].U, cx));
                            Vec bte = mat_T_vec(pool[ob].U, e);
                            for (int r = 0; r < D; ++r)
                                for (int c = 0; c < D; ++c)
                                    grad[k](r, c) += sc * (e[r] * ax[c] - bte[r] * x[c]);
                        }
                    }
                    // 2. Local anchor Gram-isometry non-degeneracy: ||(CX)^T(CX) - X^T X||_F^2 (prevents C -> 0!)
                    std::vector<Vec> CX(Xa.size());
                    for (size_t i = 0; i < Xa.size(); ++i) CX[i] = mat_vec(pool[k].U, Xa[i]);
                    double sc_iso = 0.35 / (Xa.size() * Xa.size());
                    for (size_t i = 0; i < Xa.size(); ++i) {
                        Vec e_iso{};
                        for (size_t j = 0; j < Xa.size(); ++j) {
                            double gd = vec_dot(CX[i], CX[j]) - vec_dot(Xa[i], Xa[j]);
                            for (int r = 0; r < D; ++r) e_iso[r] += gd * CX[j][r];
                        }
                        for (int r = 0; r < D; ++r)
                            for (int c = 0; c < D; ++c)
                                grad[k](r, c) += sc_iso * e_iso[r] * Xa[i][c];
                    }
                }
            }
        }

        // C. Local update with decoupled norm-preserving spectral cap (sigma <= 1.00)
        for (int k = 0; k < K; ++k) {
            if (pool[k].kappa > 0.70) continue;
            double lr = obs_present ? 0.35 : 0.14;
            Mat Un = cap_spectral(mat_sub(pool[k].U, mat_scale(grad[k], lr)), 1.00);
            step_vel += mat_norm(mat_sub(Un, pool[k].U)) / K;
            pool[k].U = Un;
        }
        if (step >= T_OPEN + T_CLOSED - 200) { late_vel_sum += step_vel; late_vel_n++; }

        // D. Local epistemic consolidation & 1-hop rewiring (every 40 steps — purely local verification!)
        if ((step + 1) % 40 == 0) {
            // D1. Empirical grounding (when observations are present)
            if (obs_present) {
                int best_k = -1; double best_gain = 0.90;
                std::vector<Vec> best_anchors;
                for (int k = 0; k < K; ++k) {
                    if (pool[k].kappa > 0.70) continue;
                    double be = 0.0, pe = 0.0; int wins = 0;
                    std::vector<Vec> cand_anch;
                    for (const auto& [x, y] : obs_va) {
                        bool cov = false;
                        for (int q = 0; q < K; ++q)
                            if (pool[q].kappa > 0.70 && vec_norm2(vec_sub(y, mat_vec(pool[q].U, x))) < 0.15 * vec_norm2(y)) { cov = true; break; }
                        if (cov) continue;
                        double ek = vec_norm2(vec_sub(y, mat_vec(pool[k].U, x)));
                        double bo = 1e9;
                        for (int q = 0; q < K; ++q) if (q != k && pool[q].kappa <= 0.70) bo = std::min(bo, vec_norm2(vec_sub(y, mat_vec(pool[q].U, x))));
                        if (ek <= bo + 1e-9) {
                            be += vec_norm2(y); pe += ek; wins++;
                            if (static_cast<int>(cand_anch.size()) < B_ANCH) cand_anch.push_back(x);
                        }
                    }
                    if (wins >= 6 && be > 1e-9) {
                        double gain = (be - pe) / be;
                        if (gain > best_gain) {
                            bool dup = false;
                            for (int q = 0; q < K; ++q)
                                if (pool[q].kappa > 0.70 && std::fabs(mat_cos(pool[k].U, pool[q].U)) > 0.85) dup = true;
                            if (!dup) { best_gain = gain; best_k = k; best_anchors = cand_anch; }
                        }
                    }
                }
                if (best_k >= 0) {
                    pool[best_k].kappa = 1.0;
                    pool[best_k].is_world = 1;
                    pool[best_k].role_obs = 1;
                    pool[best_k].anchors = best_anchors;
                    if (t_w1 < 0) t_w1 = static_cast<double>(step);
                }
            }

            // D2. Endogenous relational & meta-relational consolidation (ONLY when verified non-degenerately!)
            if (!obs_present) {
                for (int k = 0; k < K; ++k) {
                    if (pool[k].kappa > 0.70 || pool[k].src_pair_a < 0 || pool[k].src_pair_b < 0) continue;
                    int a = pool[k].src_pair_a, b = pool[k].src_pair_b;
                    if (pool[a].anchors.empty() || pool[b].anchors.empty()) continue;

                    // Check if k is a Wave-3 transitive bridge matching C23 o C12 on X_a!
                    bool is_w3 = false;
                    for (int r1 : pool[k].nbrs) {
                        if (pool[r1].kappa <= 0.70 || pool[r1].is_world) continue;
                        for (int r2 : pool[k].nbrs) {
                            if (r1 == r2 || pool[r2].kappa <= 0.70 || pool[r2].is_world) continue;
                            if (pool[r1].src_pair_a < 0 || pool[r1].src_pair_b < 0 || pool[r2].src_pair_a < 0 || pool[r2].src_pair_b < 0) continue;
                            if (anchor_subspace_overlap(pool[pool[r1].src_pair_a].anchors, pool[a].anchors) > 0.65 &&
                                anchor_subspace_overlap(pool[pool[r1].src_pair_b].anchors, pool[pool[r2].src_pair_a].anchors) > 0.65 &&
                                anchor_subspace_overlap(pool[pool[r2].src_pair_b].anchors, pool[b].anchors) > 0.65) {
                                double num = 0.0, den = 0.0;
                                for (const auto& x : pool[a].anchors) {
                                    Vec targ = mat_vec(pool[r2].U, mat_vec(pool[r1].U, x));
                                    Vec pred = mat_vec(pool[k].U, x);
                                    num += vec_norm2(vec_sub(pred, targ));
                                    den += vec_norm2(targ);
                                }
                                if (std::sqrt(num / std::max(1e-12, den)) < 0.08) {
                                    pool[k].kappa = 0.85; pool[k].is_world = 0; pool[k].role_obs = 3;
                                    if (t_w3 < 0) t_w3 = static_cast<double>(step - T_OPEN);
                                    is_w3 = true; break;
                                }
                            }
                        }
                        if (is_w3) break;
                    }
                    if (is_w3) continue;

                    // Otherwise check Wave-2 multi-operator intertwiner confirmation (>= 2 distinct pairs!)
                    if (!allow_w2_consol) continue;
                    std::vector<int> domA, domB;
                    for (int nb : pool[k].nbrs) {
                        if (pool[nb].kappa > 0.70 && pool[nb].is_world) {
                            if (anchor_subspace_overlap(pool[nb].anchors, pool[a].anchors) > 0.65) domA.push_back(nb);
                            if (anchor_subspace_overlap(pool[nb].anchors, pool[b].anchors) > 0.65) domB.push_back(nb);
                        }
                    }
                    int confirmed_pairs = 0;
                    for (int oa : domA) {
                        for (int ob : domB) {
                            auto chk = eval_intertwiner_path(pool[k].U, pool[oa].U, pool[ob].U, pool[a].anchors);
                            if (chk.rel_tens < 0.16 && chk.e_rat > 0.75 && chk.e_rat < 1.30 && chk.tgt_cov > 0.75) {
                                confirmed_pairs++; break;
                            }
                        }
                    }
                    if (confirmed_pairs >= 2) {
                        // Ensure no duplicate relation for this same (Dom A -> Dom B) already consolidated
                        bool dup = false;
                        for (int q = 0; q < K; ++q)
                            if (pool[q].kappa > 0.70 && !pool[q].is_world && pool[q].src_pair_a >= 0 && pool[q].src_pair_b >= 0 &&
                                anchor_subspace_overlap(pool[pool[q].src_pair_a].anchors, pool[a].anchors) > 0.65 &&
                                anchor_subspace_overlap(pool[pool[q].src_pair_b].anchors, pool[b].anchors) > 0.65) {
                                dup = true; break;
                            }
                        if (!dup) {
                            pool[k].kappa = 0.85; pool[k].is_world = 0; pool[k].role_obs = 2;
                            if (t_w2 < 0) t_w2 = static_cast<double>(step - T_OPEN);
                        }
                    }
                }
            }

            // D3. Strictly local 1-hop rewiring (pulling enduring empirical & relational peers into deg=6)
            for (int k = 0; k < K; ++k) {
                if (pool[k].kappa > 0.70) continue;
                for (int s = 0; s < DEG; ++s) {
                    int nb = pool[k].nbrs[s];
                    for (int nb2 : pool[nb].nbrs) {
                        if (nb2 == k || pool[nb2].kappa <= 0.70) continue;
                        bool already = false; for (int x : pool[k].nbrs) if (x == nb2) already = true;
                        if (!already) {
                            int ws = -1; double wk = 0.70;
                            for (int r = 0; r < DEG; ++r)
                                if (pool[pool[k].nbrs[r]].kappa < wk) { wk = pool[pool[k].nbrs[r]].kappa; ws = r; }
                            if (ws >= 0) pool[k].nbrs[ws] = nb2;
                        }
                    }
                }
            }
        }
    }

    // 3. Strictly Read-Only Evaluation: autonomous deployment on unseen D3 & childhood A1 retention!
    D1Res res{};
    std::vector<Mat> emp_pool, deploy_pool;
    for (int k = 0; k < K; ++k) {
        if (pool[k].kappa > 0.70) {
            if (pool[k].role_obs == 1) { res.w1_emp_units += 1.0; emp_pool.push_back(pool[k].U); deploy_pool.push_back(pool[k].U); }
            else if (pool[k].role_obs == 2 || pool[k].role_obs == 3) {
                if (pool[k].role_obs == 2) res.w2_rel_units += 1.0;
                else res.w3_meta_units += 1.0;
                // Any enduring relational bridge C (W2 or W3) can transfer empirical ops from its source manifold to target!
                int a = pool[k].src_pair_a;
                if (a >= 0) {
                    Mat Cbr = pool[k].U, CbrT{};
                    for (int i = 0; i < D; ++i) for (int j = 0; j < D; ++j) CbrT(i, j) = Cbr(j, i);
                    for (int q = 0; q < K; ++q) {
                        if (pool[q].kappa > 0.70 && pool[q].is_world &&
                            anchor_subspace_overlap(pool[q].anchors, pool[a].anchors) > 0.65) {
                            deploy_pool.push_back(mat_mul(Cbr, mat_mul(pool[q].U, CbrT)));
                        }
                    }
                }
            }
        }
    }
    res.t_w1 = (t_w1 >= 0) ? t_w1 : -1.0;
    res.t_w2 = (t_w2 >= 0) ? t_w2 : -1.0;
    res.t_w3 = (t_w3 >= 0) ? t_w3 : -1.0;
    res.w3_d3_auto_mse = autonomous_deploy_1cue(deploy_pool, probe_d3);
    res.w3_base_mse = autonomous_deploy_1cue(emp_pool, probe_d3);
    res.child_ret_mse = autonomous_deploy_1cue(emp_pool, probe_a1);
    res.late_vel = late_vel_sum / std::max(1, late_vel_n);

    if (world == World::INCOMPATIBLE_SPECTRA && (res.w2_rel_units > 0 || res.w3_meta_units > 0)) res.fp_rate = 1.0;
    if (world == World::FLAT_SINGLE && (res.w2_rel_units > 0 || res.w3_meta_units > 0)) res.fp_rate = 1.0;
    if (world == World::NOISY_TV && (res.w1_emp_units > 0 || res.w2_rel_units > 0 || res.w3_meta_units > 0)) res.fp_rate = 1.0;
    return res;
}

} // namespace

int main() {
    constexpr int kSeeds = 16;
    std::printf("=== Foundational V5 Research Exp D1: Minimal Coexisting Unscheduled Pathway-Tension Medium (D=%d, K=32, deg=6, n=%d) ===\n",
                D, kSeeds);

    const std::vector<std::pair<std::string, World>> worlds = {
        {"UNLABELED_3DOMAIN",    World::UNLABELED_3DOMAIN},
        {"INCOMPATIBLE_SPECTRA", World::INCOMPATIBLE_SPECTRA},
        {"FLAT_SINGLE",          World::FLAT_SINGLE},
        {"NOISY_TV",             World::NOISY_TV},
    };
    const std::vector<std::pair<std::string, Arm>> arms = {
        {"FULL_COEXISTING_D1",    Arm::FULL_COEXISTING_D1},
        {"NO_W2_CONSOL_ABLATION", Arm::NO_W2_CONSOL_ABLATION},
    };

    std::ofstream jf("exp_d1_unscheduled_coexisting_pathway_m5.json");
    jf << "{\n  \"experiment\": \"exp_d1_unscheduled_coexisting_pathway_tension\",\n  \"D\": " << D
       << ",\n  \"K\": 32,\n  \"seeds\": " << kSeeds << ",\n  \"worlds\": {\n";

    for (size_t wi = 0; wi < worlds.size(); ++wi) {
        std::printf("\n--- World: %s ---\n", worlds[wi].first.c_str());
        jf << "    \"" << worlds[wi].first << "\": {\n";
        for (size_t ai = 0; ai < arms.size(); ++ai) {
            D1Res agg{};
            int n_w2 = 0, n_w3 = 0;
            double sum_tw2 = 0.0, sum_tw3 = 0.0;
            for (int s = 0; s < kSeeds; ++s) {
                auto r = run_one(worlds[wi].second, arms[ai].second, 231000u + static_cast<uint32_t>(wi * 1000 + s));
                agg.w1_emp_units += r.w1_emp_units; agg.w2_rel_units += r.w2_rel_units; agg.w3_meta_units += r.w3_meta_units;
                agg.w3_d3_auto_mse += r.w3_d3_auto_mse; agg.w3_base_mse += r.w3_base_mse;
                agg.child_ret_mse += r.child_ret_mse; agg.late_vel += r.late_vel; agg.fp_rate += r.fp_rate;
                if (r.t_w2 >= 0) { sum_tw2 += r.t_w2; n_w2++; }
                if (r.t_w3 >= 0) { sum_tw3 += r.t_w3; n_w3++; }
            }
            auto div = [&](double& x) { x /= kSeeds; };
            div(agg.w1_emp_units); div(agg.w2_rel_units); div(agg.w3_meta_units);
            div(agg.w3_d3_auto_mse); div(agg.w3_base_mse); div(agg.child_ret_mse);
            div(agg.late_vel); div(agg.fp_rate);
            double mean_tw2 = (n_w2 > 0) ? (sum_tw2 / n_w2) : -1.0;
            double mean_tw3 = (n_w3 > 0) ? (sum_tw3 / n_w3) : -1.0;

            std::printf("  %-22s | W1=%.1f W2=%.2f(t=%4.0f) W3=%.2f(t=%4.0f) | D3_MSE=%.5f (base=%.5f, %4.1fx) | ret=%.5f | FP=%.3f\n",
                        arms[ai].first.c_str(), agg.w1_emp_units, agg.w2_rel_units, mean_tw2,
                        agg.w3_meta_units, mean_tw3, agg.w3_d3_auto_mse, agg.w3_base_mse,
                        agg.w3_base_mse / std::max(1e-9, agg.w3_d3_auto_mse), agg.child_ret_mse, agg.fp_rate);

            jf << "      \"" << arms[ai].first << "\": {"
               << "\"w1_emp_units\": " << agg.w1_emp_units
               << ", \"w2_rel_units\": " << agg.w2_rel_units
               << ", \"w3_meta_units\": " << agg.w3_meta_units
               << ", \"w2_rate\": " << (static_cast<double>(n_w2) / kSeeds)
               << ", \"w3_rate\": " << (static_cast<double>(n_w3) / kSeeds)
               << ", \"mean_t_w2\": " << mean_tw2
               << ", \"mean_t_w3\": " << mean_tw3
               << ", \"w3_d3_auto_mse\": " << agg.w3_d3_auto_mse
               << ", \"w3_base_mse\": " << agg.w3_base_mse
               << ", \"child_ret_mse\": " << agg.child_ret_mse
               << ", \"late_vel\": " << agg.late_vel
               << ", \"fp_rate\": " << agg.fp_rate << "}"
               << (ai + 1 < arms.size() ? "," : "") << "\n";
        }
        jf << "    }" << (wi + 1 < worlds.size() ? "," : "") << "\n";
    }
    jf << "  }\n}\n";
    return 0;
}
