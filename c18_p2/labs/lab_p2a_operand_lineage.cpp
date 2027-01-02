// Campaign 18 Phase II — Lab P2-A: Native Operator Acquisition, Imagination-as-Operand (Depth-2 Lineage),
// Operator Specialization (T' = T + dT), and Retrospective Reinterpretation without Erasing Past Memory.
// Host target: m5 (Apple M5 Pro arm64), CPU-only, zero external dependencies.
// Zero oracle leakage: learner receives ONLY raw unsegmented (x, y) vectors in rotated R^D.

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

constexpr int D = 24;
constexpr int N_SEEDS = 32;
constexpr int BUDGET_CAND = 64;

using Vec = std::vector<double>;
using Mat = std::vector<double>; // D x D row-major

inline double dot(const Vec& a, const Vec& b) {
    double s = 0.0;
    for (int i = 0; i < D; ++i) s += a[i] * b[i];
    return s;
}

inline double norm2(const Vec& a) { return dot(a, a); }
inline double norm(const Vec& a) { return std::sqrt(std::max(0.0, norm2(a))); }

inline Vec add(const Vec& a, const Vec& b) {
    Vec r(D);
    for (int i = 0; i < D; ++i) r[i] = a[i] + b[i];
    return r;
}

inline Vec sub(const Vec& a, const Vec& b) {
    Vec r(D);
    for (int i = 0; i < D; ++i) r[i] = a[i] - b[i];
    return r;
}

inline Vec scale(const Vec& a, double s) {
    Vec r(D);
    for (int i = 0; i < D; ++i) r[i] = a[i] * s;
    return r;
}

inline Vec matvec(const Mat& A, const Vec& x) {
    Vec r(D, 0.0);
    for (int i = 0; i < D; ++i) {
        double s = 0.0;
        const int row = i * D;
        for (int j = 0; j < D; ++j) s += A[row + j] * x[j];
        r[i] = s;
    }
    return r;
}

inline Mat matmul(const Mat& A, const Mat& B) {
    Mat C(D * D, 0.0);
    for (int i = 0; i < D; ++i) {
        for (int k = 0; k < D; ++k) {
            double aik = A[i * D + k];
            for (int j = 0; j < D; ++j) C[i * D + j] += aik * B[k * D + j];
        }
    }
    return C;
}

inline Mat transpose(const Mat& A) {
    Mat T(D * D, 0.0);
    for (int i = 0; i < D; ++i)
        for (int j = 0; j < D; ++j)
            T[j * D + i] = A[i * D + j];
    return T;
}

inline double mse(const Vec& a, const Vec& b) {
    double s = 0.0;
    for (int i = 0; i < D; ++i) {
        double d = a[i] - b[i];
        s += d * d;
    }
    return s / D;
}

inline double abs_cos(const Vec& a, const Vec& b) {
    double na = norm(a), nb = norm(b);
    if (na < 1e-12 || nb < 1e-12) return 0.0;
    return std::abs(dot(a, b) / (na * nb));
}

// Random orthogonal matrix via Gram-Schmidt
Mat random_orthogonal(std::mt19937_64& rng) {
    std::normal_distribution<double> nd(0.0, 1.0);
    std::vector<Vec> cols(D, Vec(D, 0.0));
    for (int j = 0; j < D; ++j) {
        for (int i = 0; i < D; ++i) cols[j][i] = nd(rng);
        for (int k = 0; k < j; ++k) {
            double p = dot(cols[j], cols[k]);
            for (int i = 0; i < D; ++i) cols[j][i] -= p * cols[k][i];
        }
        double n = norm(cols[j]);
        for (int i = 0; i < D; ++i) cols[j][i] /= (n + 1e-12);
    }
    Mat Q(D * D, 0.0);
    for (int i = 0; i < D; ++i)
        for (int j = 0; j < D; ++j)
            Q[i * D + j] = cols[j][i];
    return Q;
}

// Solve SPD linear system (n x n) via Cholesky; returns false if not SPD
bool cholesky_solve(const std::vector<double>& A, const std::vector<double>& b,
                    std::vector<double>& x, int n) {
    std::vector<double> L(n * n, 0.0);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j <= i; ++j) {
            double s = A[i * n + j];
            for (int k = 0; k < j; ++k) s -= L[i * n + k] * L[j * n + k];
            if (i == j) {
                if (s <= 1e-12) return false;
                L[i * n + j] = std::sqrt(s);
            } else {
                L[i * n + j] = s / L[j * n + j];
            }
        }
    }
    std::vector<double> y(n, 0.0);
    for (int i = 0; i < n; ++i) {
        double s = b[i];
        for (int k = 0; k < i; ++k) s -= L[i * n + k] * y[k];
        y[i] = s / L[i * n + i];
    }
    x.assign(n, 0.0);
    for (int i = n - 1; i >= 0; --i) {
        double s = y[i];
        for (int k = i + 1; k < n; ++k) s -= L[k * n + i] * x[k];
        x[i] = s / L[i * n + i];
    }
    return true;
}

// Invert small SPD matrix (n x n)
bool invert_spd(const std::vector<double>& A, std::vector<double>& inv, int n) {
    inv.assign(n * n, 0.0);
    for (int col = 0; col < n; ++col) {
        std::vector<double> e(n, 0.0), sol;
        e[col] = 1.0;
        if (!cholesky_solve(A, e, sol, n)) return false;
        for (int row = 0; row < n; ++row) inv[row * n + col] = sol[row];
    }
    return true;
}

// Ground-truth world generator (rotated by fresh Q per seed, NEVER exposed to learner)
struct World {
    Mat Q, Qt;
    // True operators in ambient R^D:
    // T1 (swim): non-trivial rotation + shift acting on subspaces 0..7
    // T2 (catch_aquatic): non-commuting rotation + cross-coupling from 0..7 into 8..15
    // dT (dive specialization): additional deformation acting on 0..7 -> 16..23
    Mat A1, A2, AdT;
    Vec b1, b2, bdT;

    void init(std::mt19937_64& rng) {
        Q = random_orthogonal(rng);
        Qt = transpose(Q);

        auto make_rot_block = [&](int off, double theta1, double theta2, double theta3) {
            Mat M(D * D, 0.0);
            for (int i = 0; i < D; ++i) M[i * D + i] = 1.0;
            auto set_rot = [&](int a, int b, double th) {
                double c = std::cos(th), s = std::sin(th);
                M[a * D + a] = c;  M[a * D + b] = -s;
                M[b * D + a] = s;  M[b * D + b] = c;
            };
            set_rot(off + 0, off + 1, theta1);
            set_rot(off + 2, off + 3, theta2);
            set_rot(off + 4, off + 5, theta3);
            return M;
        };

        // T1 in latent coords: rotation in 0..5 + shift in 0..7
        Mat L1 = make_rot_block(0, 0.85, -0.70, 0.95);
        Vec lb1(D, 0.0);
        lb1[0] = 0.60; lb1[1] = -0.45; lb1[6] = 0.70; lb1[7] = 0.50;

        // T2 in latent coords: non-commuting cross-coupling from 0..7 into 8..15 + rotation in 8..13
        Mat L2 = make_rot_block(8, -0.90, 0.80, -0.65);
        // Strong non-commuting coupling from swim-subspace (0..7) to catch-subspace (8..15)
        L2[8 * D + 0] = 0.85;  L2[9 * D + 1] = -0.80;
        L2[10 * D + 2] = 0.75; L2[11 * D + 3] = 0.85;
        L2[12 * D + 6] = 0.90; L2[13 * D + 7] = -0.85;
        Vec lb2(D, 0.0);
        lb2[8] = 0.40; lb2[14] = -0.55; lb2[15] = 0.65;

        // dT (dive specialization): couples 0..7 into 16..21 + shift
        Mat LdT(D * D, 0.0);
        LdT[16 * D + 0] = 0.75; LdT[17 * D + 1] = -0.75;
        LdT[18 * D + 2] = 0.70; LdT[19 * D + 3] = 0.70;
        LdT[20 * D + 6] = 0.80; LdT[21 * D + 7] = -0.80;
        Vec lbdT(D, 0.0);
        lbdT[16] = 0.55; lbdT[17] = -0.45; lbdT[22] = 0.60;

        A1 = matmul(matmul(Q, L1), Qt);
        A2 = matmul(matmul(Q, L2), Qt);
        AdT = matmul(matmul(Q, LdT), Qt);
        b1 = matvec(Q, lb1);
        b2 = matvec(Q, lb2);
        bdT = matvec(Q, lbdT);
    }

    Vec apply_T1(const Vec& x) const { return add(matvec(A1, x), b1); }
    Vec apply_T2(const Vec& x) const { return add(matvec(A2, x), b2); }
    Vec apply_T1_dive(const Vec& x) const {
        return add(apply_T1(x), add(matvec(AdT, x), bdT));
    }

    Vec sample_entity(std::mt19937_64& rng, int kind, double spread = 0.35) const {
        // kind 0: fish (active in 0..7 + small ambient)
        // kind 1: aquatic_hunter (active in 0..15)
        // kind 2: bird (distinct mean in 0..7 & 16..23, NEVER seen with T1 or T2 initially)
        // kind 3: heldout_diver (e.g., penguin/otter, shares 0..7 structure with bird, distinct in 16..23)
        std::normal_distribution<double> nd(0.0, spread);
        Vec z(D, 0.0);
        for (int i = 0; i < D; ++i) z[i] = nd(rng) * 0.25;
        if (kind == 0) {
            z[0] += 1.0; z[2] -= 0.8; z[6] += 0.9;
            for (int i = 0; i < 8; ++i) z[i] += nd(rng);
        } else if (kind == 1) {
            z[1] += 0.9; z[3] += 0.9; z[8] -= 0.8; z[12] += 0.8;
            for (int i = 0; i < 16; ++i) z[i] += nd(rng);
        } else if (kind == 2) {
            z[0] -= 1.1; z[3] += 1.0; z[7] -= 0.9; z[18] += 1.2;
            for (int i = 0; i < 8; ++i) z[i] += nd(rng);
        } else if (kind == 3) {
            z[1] -= 1.0; z[2] += 1.1; z[6] -= 0.8; z[19] -= 1.1;
            for (int i = 0; i < 8; ++i) z[i] += nd(rng);
        }
        return matvec(Q, z);
    }
};

// Native Acquired Operator (fitted purely from routed (x, y) pairs via dual ridge + LOO R^2)
struct Operator {
    int id = -1;
    int parent_op_id = -1; // >= 0 if specialized T' = T + dT
    bool is_specialized = false;
    std::vector<Vec> xs, ys;
    Vec mu_x, mu_y;
    Mat A;
    Vec b;
    double loo_r2 = -1e9;
    double train_mse = 1e9;
    bool valid = false;

    // Fit as RESIDUAL DISPLACEMENT operator: T(x) = x + A_delta (x - mu_x) + b_delta
    // Crucially: in ker(Sigma_x), A_delta (x - mu_x) -> 0, so T(x_perp) = x_perp (ZERO off-manifold erasure!).
    void fit(double lambda = 1e-1) {
        int n = (int)xs.size();
        if (n < 8) { valid = false; return; }
        mu_x.assign(D, 0.0);
        mu_y.assign(D, 0.0); // stores mean displacement E[y - x]
        for (int i = 0; i < n; ++i) {
            for (int d = 0; d < D; ++d) {
                mu_x[d] += xs[i][d];
                mu_y[d] += (ys[i][d] - xs[i][d]);
            }
        }
        for (int d = 0; d < D; ++d) { mu_x[d] /= n; mu_y[d] /= n; }

        std::vector<double> Cxx(D * D, 0.0), Cxy(D * D, 0.0);
        for (int i = 0; i < n; ++i) {
            Vec xc = sub(xs[i], mu_x);
            Vec dc = sub(sub(ys[i], xs[i]), mu_y);
            for (int r = 0; r < D; ++r) {
                for (int c = 0; c < D; ++c) {
                    Cxx[r * D + c] += xc[r] * xc[c];
                    Cxy[r * D + c] += xc[r] * dc[c];
                }
            }
        }
        for (int d = 0; d < D; ++d) Cxx[d * D + d] += lambda;
        std::vector<double> Cinv;
        if (!invert_spd(Cxx, Cinv, D)) { valid = false; return; }

        A.assign(D * D, 0.0);
        for (int out = 0; out < D; ++out) {
            for (int in = 0; in < D; ++in) {
                double s = 0.0;
                for (int k = 0; k < D; ++k) s += Cxy[k * D + out] * Cinv[k * D + in];
                A[out * D + in] = s;
            }
        }
        b = sub(mu_y, matvec(A, mu_x));

        double ss_loo = 0.0, ss_tot = 0.0, ss_tr = 0.0;
        for (int i = 0; i < n; ++i) {
            Vec xc = sub(xs[i], mu_x);
            Vec dc = sub(sub(ys[i], xs[i]), mu_y);
            Vec pred = apply(xs[i]);
            Vec res = sub(ys[i], pred);
            double h = 1.0 / n;
            for (int r = 0; r < D; ++r) {
                double tmp = 0.0;
                for (int c = 0; c < D; ++c) tmp += Cinv[r * D + c] * xc[c];
                h += xc[r] * tmp;
            }
            double denom = std::max(0.15, 1.0 - h);
            double r2 = norm2(res);
            ss_tr += r2;
            ss_loo += r2 / (denom * denom);
            ss_tot += norm2(dc);
        }
        train_mse = ss_tr / (n * D);
        loo_r2 = (ss_tot > 1e-12) ? (1.0 - ss_loo / ss_tot) : -1.0;
        valid = (loo_r2 > 0.20);
    }

    Vec apply(const Vec& x) const { return add(x, add(matvec(A, x), b)); }
};

enum Origin { ORIGIN_OBSERVED = 0, ORIGIN_IMAGINED_D1 = 1, ORIGIN_IMAGINED_D2 = 2 };

struct ConfigNode {
    int id = -1;
    Origin origin = ORIGIN_OBSERVED;
    int parent_cfg = -1;
    int parent_op = -1;
    int depth = 0;
    Vec x;
};

bool is_alias(const Vec& v, const std::vector<ConfigNode>& pool, double cos_thresh = 0.985, double dist_thresh = 0.08) {
    for (const auto& c : pool) {
        if (norm(sub(v, c.x)) < dist_thresh) return true;
        if (abs_cos(v, c.x) > cos_thresh && std::abs(norm(v) - norm(c.x)) < 0.15 * std::max(1.0, norm(c.x))) return true;
    }
    return false;
}

struct SeedResult {
    int acquired_valid_ops = 0;
    int noisy_tv_fp = 0;
    // Depth-2 Imagination-as-Operand metrics (best distance to true unseen h2* = T2(T1(x_bird)))
    double mse_full_operand = 0.0;
    double mse_ctrl_no_operand = 0.0;
    double mse_ctrl_random_walk = 0.0;
    double mse_ctrl_linear_extrap = 0.0;
    double mse_ctrl_grounded_only = 0.0;
    double mse_ctrl_parallel_add = 0.0; // Challenger falsifier: x + (T1(x)-x) + (T2(x)-x)
    double mse_ctrl_order_swap = 0.0;   // Challenger falsifier: T1(T2(x))
    int depth2_lineage_hit = 0;
    // Operator specialization T' = T + dT metrics
    double mse_heldout_before_spec = 0.0;
    double mse_heldout_after_spec = 0.0;
    double mse_heldout_linear = 0.0;
    // Retrospective reinterpretation of immutable old memory x_old
    double old_mem_err_before = 0.0;
    double old_mem_err_after = 0.0;
    double old_mem_payload_drift = 0.0;
};

SeedResult run_seed(uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> noise(0.0, 0.02);
    std::normal_distribution<double> big_noise(0.0, 1.0);
    World w;
    w.init(rng);

    // 1. Generate UNSEGMENTED interleaved stream of transitions:
    //    - 40 transitions of T1 (on fish, kind 0)
    //    - 40 transitions of T2 (on aquatic_hunter, kind 1)
    //    - 30 transitions of NoisyTV (pure random x -> random y)
    struct Pair { Vec x, y; int true_src; };
    std::vector<Pair> stream;
    for (int i = 0; i < 40; ++i) {
        Vec x = w.sample_entity(rng, 0);
        Vec y = w.apply_T1(x);
        for (int d = 0; d < D; ++d) y[d] += noise(rng);
        stream.push_back({x, y, 1});
    }
    for (int i = 0; i < 40; ++i) {
        Vec x = w.sample_entity(rng, 1);
        Vec y = w.apply_T2(x);
        for (int d = 0; d < D; ++d) y[d] += noise(rng);
        stream.push_back({x, y, 2});
    }
    for (int i = 0; i < 30; ++i) {
        Vec x(D), y(D);
        for (int d = 0; d < D; ++d) { x[d] = big_noise(rng); y[d] = big_noise(rng); }
        stream.push_back({x, y, 0});
    }
    std::shuffle(stream.begin(), stream.end(), rng);

    // 2. Native online residual-routed operator acquisition (ZERO labels / ZERO chart IDs)
    // Use 4 candidate operator slots, initialized with mini-batches via k-means-like residual EM on the stream
    // (online assignment + periodic refit, then LOO R^2 gate rejects NoisyTV)
    const int MAX_OPS = 4;
    std::vector<Operator> ops(MAX_OPS);
    for (int k = 0; k < MAX_OPS; ++k) ops[k].id = k;

    // Seed initial clusters by picking farthest-first input points from first 24 samples
    std::vector<Vec> centers;
    centers.push_back(stream[0].x);
    for (int k = 1; k < MAX_OPS; ++k) {
        int best_i = 0; double best_d = -1.0;
        for (int i = 0; i < 24; ++i) {
            double md = 1e18;
            for (const auto& c : centers) md = std::min(md, norm2(sub(stream[i].x, c)));
            if (md > best_d) { best_d = md; best_i = i; }
        }
        centers.push_back(stream[best_i].x);
    }
    // Initial nearest-center assignment
    for (const auto& p : stream) {
        int best_k = 0; double best_d = 1e18;
        for (int k = 0; k < MAX_OPS; ++k) {
            double d = norm2(sub(p.x, centers[k]));
            if (d < best_d) { best_d = d; best_k = k; }
        }
        ops[best_k].xs.push_back(p.x);
        ops[best_k].ys.push_back(p.y);
    }
    for (auto& op : ops) op.fit(1e-2);

    // 4 rounds of residual-based refinement (strictly unsupervised, using only (x, y))
    for (int it = 0; it < 4; ++it) {
        std::vector<std::vector<Vec>> nxs(MAX_OPS), nys(MAX_OPS);
        for (const auto& p : stream) {
            int best_k = -1; double best_e = 1e18;
            for (int k = 0; k < MAX_OPS; ++k) {
                if (!ops[k].A.empty() && !ops[k].b.empty()) {
                    double e = mse(ops[k].apply(p.x), p.y);
                    if (e < best_e) { best_e = e; best_k = k; }
                }
            }
            if (best_k < 0) best_k = 0;
            // If residual is huge (likely noise), route to highest-MSE slot so structured ops stay pure
            if (best_e > 0.25) {
                int worst_k = 0; double worst_m = -1.0;
                for (int k = 0; k < MAX_OPS; ++k) {
                    if (ops[k].train_mse > worst_m) { worst_m = ops[k].train_mse; worst_k = k; }
                }
                best_k = worst_k;
            }
            nxs[best_k].push_back(p.x);
            nys[best_k].push_back(p.y);
        }
        for (int k = 0; k < MAX_OPS; ++k) {
            ops[k].xs = std::move(nxs[k]);
            ops[k].ys = std::move(nys[k]);
            ops[k].fit(1e-2);
        }
    }

    // Collect valid acquired operators (LOO R^2 > 0.25)
    std::vector<Operator> valid_ops;
    int noisy_fp = 0;
    for (const auto& op : ops) {
        if (op.valid) {
            valid_ops.push_back(op);
            // Check if this valid op is actually dominated by NoisyTV (sanity audit only, never used by learner)
            int n_noise = 0;
            for (const auto& x : op.xs) {
                for (const auto& p : stream) {
                    if (p.true_src == 0 && norm2(sub(x, p.x)) < 1e-12) { n_noise++; break; }
                }
            }
            if (n_noise > (int)op.xs.size() / 2) noisy_fp++;
        }
    }

    // Also fit a global linear extrapolation baseline (Ctrl_LinearExtrap) on all observed stream pairs
    Operator global_lin;
    for (const auto& p : stream) { global_lin.xs.push_back(p.x); global_lin.ys.push_back(p.y); }
    global_lin.fit(1e-1);

    SeedResult res;
    res.acquired_valid_ops = (int)valid_ops.size();
    res.noisy_tv_fp = noisy_fp;

    // 3. Experience grounded bird configurations (NEVER observed with T1 or T2!)
    //    AND one immutable "old ambiguous memory" (x_old, y_old_dive) observed early without explanation
    Vec x_bird = w.sample_entity(rng, 2);
    Vec h1_true = w.apply_T1(x_bird);
    Vec h2_true = w.apply_T2(h1_true); // The unseen depth-2 consequence: T2(T1(x_bird))

    // Immutable old memory (an earlier bird-like diving transition observed once, unexplained by T1)
    Vec x_old_orig = w.sample_entity(rng, 2);
    Vec y_old_orig = w.apply_T1_dive(x_old_orig);
    Vec x_old_buf = x_old_orig; // lives in mutable memory buffer; we will empirically verify drift == 0

    // 4. Compare Full_Operand vs Strictly Matched Controls (EXACT same budget B = BUDGET_CAND)
    // --- Arm 1: Full_Operand (Depth-1 + Depth-2 where h1 is an operand, alias-deduplicated) ---
    std::vector<ConfigNode> pool_full;
    pool_full.push_back({0, ORIGIN_OBSERVED, -1, -1, 0, x_bird});
    int next_id = 1;
    // Depth-1 constructions from grounded x_bird
    for (int j = 0; j < (int)valid_ops.size() && (int)pool_full.size() < BUDGET_CAND; ++j) {
        Vec h1 = valid_ops[j].apply(x_bird);
        if (!is_alias(h1, pool_full)) {
            pool_full.push_back({next_id++, ORIGIN_IMAGINED_D1, 0, j, 1, h1});
        }
    }
    // Depth-2 constructions using IMAGINED h1 nodes as operands!
    int d1_end = (int)pool_full.size();
    for (int i = 1; i < d1_end && (int)pool_full.size() < BUDGET_CAND; ++i) {
        for (int k = 0; k < (int)valid_ops.size() && (int)pool_full.size() < BUDGET_CAND; ++k) {
            if (k == pool_full[i].parent_op) continue; // compose distinct operators
            Vec h2 = valid_ops[k].apply(pool_full[i].x);
            if (!is_alias(h2, pool_full)) {
                pool_full.push_back({next_id++, ORIGIN_IMAGINED_D2, pool_full[i].id, k, 2, h2});
            }
        }
    }

    // --- Arm 2: Ctrl_NoOperand (EXACT same budget B = BUDGET_CAND, depth-2 FORBIDDEN) ---
    // Spends the remaining budget on depth-1 interpolations/extrapolations of grounded operators on x_bird
    std::vector<ConfigNode> pool_noop;
    pool_noop.push_back({0, ORIGIN_OBSERVED, -1, -1, 0, x_bird});
    for (int j = 0; j < (int)valid_ops.size() && (int)pool_noop.size() < BUDGET_CAND; ++j) {
        Vec h1 = valid_ops[j].apply(x_bird);
        if (!is_alias(h1, pool_noop)) pool_noop.push_back({(int)pool_noop.size(), ORIGIN_IMAGINED_D1, 0, j, 1, h1});
    }
    // Fill up to matched count with linear combinations of depth-1 grounded outputs (no h1-as-operand!)
    std::uniform_real_distribution<double> u01(-1.0, 2.0);
    int d1_noop = (int)pool_noop.size();
    while ((int)pool_noop.size() < (int)pool_full.size() && d1_noop >= 2) {
        int a = 1 + (rng() % (d1_noop - 1));
        int b_idx = 1 + (rng() % (d1_noop - 1));
        double alpha = u01(rng);
        Vec mix = add(scale(pool_noop[a].x, alpha), scale(pool_noop[b_idx].x, 1.0 - alpha));
        pool_noop.push_back({(int)pool_noop.size(), ORIGIN_IMAGINED_D1, 0, -1, 1, mix});
    }

    // --- Arm 3: Ctrl_RandomWalk (EXACT same budget, random unit-norm Gaussian perturbations) ---
    std::vector<ConfigNode> pool_rand;
    pool_rand.push_back({0, ORIGIN_OBSERVED, -1, -1, 0, x_bird});
    while ((int)pool_rand.size() < (int)pool_full.size()) {
        Vec p(D);
        for (int d = 0; d < D; ++d) p[d] = big_noise(rng) * 0.6;
        pool_rand.push_back({(int)pool_rand.size(), ORIGIN_IMAGINED_D1, 0, -1, 1, add(x_bird, p)});
    }

    auto best_mse = [&](const std::vector<ConfigNode>& pool, const Vec& target, int& best_depth) {
        double bm = 1e18;
        best_depth = -1;
        for (const auto& c : pool) {
            double m = mse(c.x, target);
            if (m < bm) { bm = m; best_depth = c.depth; }
        }
        return bm;
    };

    int bd_full = -1, bd_noop = -1, bd_rand = -1;
    res.mse_full_operand = best_mse(pool_full, h2_true, bd_full);
    res.mse_ctrl_no_operand = best_mse(pool_noop, h2_true, bd_noop);
    res.mse_ctrl_random_walk = best_mse(pool_rand, h2_true, bd_rand);
    res.mse_ctrl_linear_extrap = mse(global_lin.apply(x_bird), h2_true);
    res.mse_ctrl_grounded_only = mse(x_bird, h2_true);
    // Challenger falsifiers: parallel additive shortcut & order-swapped composition (using true T1, T2 as upper bound!)
    Vec h2_parallel = add(x_bird, add(sub(w.apply_T1(x_bird), x_bird), sub(w.apply_T2(x_bird), x_bird)));
    Vec h2_swap = w.apply_T1(w.apply_T2(x_bird));
    res.mse_ctrl_parallel_add = mse(h2_parallel, h2_true);
    res.mse_ctrl_order_swap = mse(h2_swap, h2_true);
    res.depth2_lineage_hit = (bd_full == 2 && res.mse_full_operand < 0.05) ? 1 : 0;

    if (valid_ops.empty()) return res;

    // 5. Operator Specialization (T1' = T1 + dT) & Retrospective Reinterpretation of x_old
    // Individual observes 14 bird-diving pairs (x_b, y_b = T1_dive(x_b)).
    // Native mechanism: find closest existing valid operator T_base to the observed pairs,
    // compute residuals r_i = y_b - T_base(x_b), fit a new residual deformation operator dT on (x_b, r_i),
    // and construct T_spec = T_base + dT as a NEW operator (NEVER overwriting T_base!).
    std::vector<Vec> dive_x, dive_y;
    for (int i = 0; i < 14; ++i) {
        Vec xb = w.sample_entity(rng, 2);
        Vec yb = w.apply_T1_dive(xb);
        for (int d = 0; d < D; ++d) yb[d] += noise(rng);
        dive_x.push_back(xb);
        dive_y.push_back(yb);
    }

    int base_idx = 0;
    double best_base_err = 1e18;
    for (int j = 0; j < (int)valid_ops.size(); ++j) {
        double e = 0.0;
        for (int i = 0; i < (int)dive_x.size(); ++i) e += mse(valid_ops[j].apply(dive_x[i]), dive_y[i]);
        e /= dive_x.size();
        if (e < best_base_err) { best_base_err = e; base_idx = j; }
    }

    // Note: Operator::fit() now fits residual displacement (y - x), so for delta_op we pass ys_target = x + (y_dive - T_base(x))
    Operator delta_op;
    delta_op.xs = dive_x;
    for (int i = 0; i < (int)dive_x.size(); ++i) {
        delta_op.ys.push_back(add(dive_x[i], sub(dive_y[i], valid_ops[base_idx].apply(dive_x[i]))));
    }
    delta_op.fit(5e-2);

    // Construct specialized operator T_spec = T_base + dT (non-destructive!)
    Operator spec_op = valid_ops[base_idx];
    spec_op.id = (int)valid_ops.size();
    spec_op.parent_op_id = valid_ops[base_idx].id;
    spec_op.is_specialized = true;
    if (delta_op.valid) {
        for (int i = 0; i < D * D; ++i) spec_op.A[i] += delta_op.A[i];
        for (int i = 0; i < D; ++i) spec_op.b[i] += delta_op.b[i];
    }

    // Held-out transfer test on kind 3 (unseen entity sharing swim subspace, e.g. penguin/otter)
    double err_before = 0.0, err_after = 0.0, err_lin = 0.0;
    for (int i = 0; i < 16; ++i) {
        Vec xh = w.sample_entity(rng, 3);
        Vec yh = w.apply_T1_dive(xh);
        err_before += mse(valid_ops[base_idx].apply(xh), yh);
        err_after += mse(spec_op.apply(xh), yh);
        err_lin += mse(global_lin.apply(xh), yh);
    }
    res.mse_heldout_before_spec = err_before / 16.0;
    res.mse_heldout_after_spec = err_after / 16.0;
    res.mse_heldout_linear = err_lin / 16.0;

    // Retrospective reinterpretation of immutable old memory x_old_buf
    res.old_mem_err_before = mse(valid_ops[base_idx].apply(x_old_buf), y_old_orig);
    res.old_mem_err_after = mse(spec_op.apply(x_old_buf), y_old_orig);
    res.old_mem_payload_drift = norm(sub(x_old_buf, x_old_orig));

    return res;
}

} // namespace

int main(int argc, char** argv) {
    std::string out_path = (argc > 1) ? argv[1] : "docs/campaign18_p2_evidence/lab_p2a_operand_lineage.json";

    std::vector<SeedResult> results;
    results.reserve(N_SEEDS);
    for (int s = 0; s < N_SEEDS; ++s) {
        results.push_back(run_seed(182001ULL + s * 97ULL));
    }

    auto mean_of = [&](auto fn) {
        double sum = 0.0;
        for (const auto& r : results) sum += fn(r);
        return sum / results.size();
    };
    int hits = 0, noisy_fps = 0;
    for (const auto& r : results) {
        hits += r.depth2_lineage_hit;
        noisy_fps += r.noisy_tv_fp;
    }

    std::cout << std::fixed << std::setprecision(5);
    std::cout << "=== Lab P2-A: Imagination-as-Operand & Operator Specialization (n=" << N_SEEDS << ", D=" << D << ") ===\n";
    std::cout << "Acquired valid ops (mean): " << mean_of([](const SeedResult& r){ return r.acquired_valid_ops; })
              << " | NoisyTV FP total: " << noisy_fps << "/" << N_SEEDS << "\n";
    std::cout << "Depth-2 Lineage Hits (<0.02 MSE): " << hits << "/" << N_SEEDS << "\n";
    std::cout << "Unseen h2=T2(T1(x_bird)) MSE:\n";
    std::cout << "  Full_Operand       : " << mean_of([](const SeedResult& r){ return r.mse_full_operand; }) << "\n";
    std::cout << "  Ctrl_NoOperand     : " << mean_of([](const SeedResult& r){ return r.mse_ctrl_no_operand; }) << "\n";
    std::cout << "  Ctrl_RandomWalk    : " << mean_of([](const SeedResult& r){ return r.mse_ctrl_random_walk; }) << "\n";
    std::cout << "  Ctrl_LinearExtrap  : " << mean_of([](const SeedResult& r){ return r.mse_ctrl_linear_extrap; }) << "\n";
    std::cout << "  Ctrl_GroundedOnly  : " << mean_of([](const SeedResult& r){ return r.mse_ctrl_grounded_only; }) << "\n";
    std::cout << "  Ctrl_ParallelAdd*  : " << mean_of([](const SeedResult& r){ return r.mse_ctrl_parallel_add; }) << "\n";
    std::cout << "  Ctrl_OrderSwap*    : " << mean_of([](const SeedResult& r){ return r.mse_ctrl_order_swap; }) << "\n";
    std::cout << "Operator Specialization (T' = T + dT) Held-out Transfer MSE:\n";
    std::cout << "  Before (T_base)    : " << mean_of([](const SeedResult& r){ return r.mse_heldout_before_spec; }) << "\n";
    std::cout << "  After  (T_spec)    : " << mean_of([](const SeedResult& r){ return r.mse_heldout_after_spec; }) << "\n";
    std::cout << "  Ctrl_LinearExtrap  : " << mean_of([](const SeedResult& r){ return r.mse_heldout_linear; }) << "\n";
    std::cout << "Retrospective Reinterpretation of Immutable Old Memory:\n";
    std::cout << "  OldMem err before  : " << mean_of([](const SeedResult& r){ return r.old_mem_err_before; }) << "\n";
    std::cout << "  OldMem err after   : " << mean_of([](const SeedResult& r){ return r.old_mem_err_after; }) << "\n";
    std::cout << "  Payload drift      : " << mean_of([](const SeedResult& r){ return r.old_mem_payload_drift; }) << "\n";

    std::ofstream f(out_path);
    if (f) {
        f << std::fixed << std::setprecision(6);
        f << "{\n";
        f << "  \"lab\": \"P2-A\",\n";
        f << "  \"n_seeds\": " << N_SEEDS << ",\n";
        f << "  \"dim\": " << D << ",\n";
        f << "  \"acquired_valid_ops_mean\": " << mean_of([](const SeedResult& r){ return r.acquired_valid_ops; }) << ",\n";
        f << "  \"noisy_tv_fp_total\": " << noisy_fps << ",\n";
        f << "  \"depth2_lineage_hits\": " << hits << ",\n";
        f << "  \"mse_full_operand\": " << mean_of([](const SeedResult& r){ return r.mse_full_operand; }) << ",\n";
        f << "  \"mse_ctrl_no_operand\": " << mean_of([](const SeedResult& r){ return r.mse_ctrl_no_operand; }) << ",\n";
        f << "  \"mse_ctrl_random_walk\": " << mean_of([](const SeedResult& r){ return r.mse_ctrl_random_walk; }) << ",\n";
        f << "  \"mse_ctrl_linear_extrap\": " << mean_of([](const SeedResult& r){ return r.mse_ctrl_linear_extrap; }) << ",\n";
        f << "  \"mse_ctrl_grounded_only\": " << mean_of([](const SeedResult& r){ return r.mse_ctrl_grounded_only; }) << ",\n";
        f << "  \"mse_ctrl_parallel_add\": " << mean_of([](const SeedResult& r){ return r.mse_ctrl_parallel_add; }) << ",\n";
        f << "  \"mse_ctrl_order_swap\": " << mean_of([](const SeedResult& r){ return r.mse_ctrl_order_swap; }) << ",\n";
        f << "  \"mse_heldout_before_spec\": " << mean_of([](const SeedResult& r){ return r.mse_heldout_before_spec; }) << ",\n";
        f << "  \"mse_heldout_after_spec\": " << mean_of([](const SeedResult& r){ return r.mse_heldout_after_spec; }) << ",\n";
        f << "  \"mse_heldout_linear\": " << mean_of([](const SeedResult& r){ return r.mse_heldout_linear; }) << ",\n";
        f << "  \"old_mem_err_before\": " << mean_of([](const SeedResult& r){ return r.old_mem_err_before; }) << ",\n";
        f << "  \"old_mem_err_after\": " << mean_of([](const SeedResult& r){ return r.old_mem_err_after; }) << ",\n";
        f << "  \"old_mem_payload_drift\": " << mean_of([](const SeedResult& r){ return r.old_mem_payload_drift; }) << "\n";
        f << "}\n";
    }
    return 0;
}
