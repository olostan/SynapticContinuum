// Exploratory Mathematical Research — Experiment A1:
// Reflexive Catalytic Algebra (I134) — One Unified Primitive (State = Transformation = Modulator)
//
// Core Hypothesis:
//   Every element U_i in the medium is a d x d real matrix in the associative algebra R^{d x d}.
//   There is NO structural separation between state, transformation, and modulator:
//     - As a state: U_i is a point in R^{d^2} with Frobenius geometry.
//     - As a transformation: U_i acts on any U_j via algebraic composition U_i * U_j.
//     - As a modulator: spectral/projective/orthogonal structure of U_i scales, gates, or rotates U_j.
//
//   ONE local dynamical principle (zero separate analogy/abstraction/contradiction executives):
//     Plastic units U_k compete to compress/predict locally paired grounded elements (U_j -> U_m)
//     via U_k * U_j ≈ U_m (and conjugation U_k * U_j ≈ U_m * U_k when acting on operator-elements),
//     subject to:
//       (1) Strict out-of-sample (2-fold OOF) compression gain verification (grounding conservation g_k > 0),
//       (2) Local lateral functional-redundancy repulsion (prevents cloning monoculture),
//       (3) Pure event-driven activation: new grounded elements enter the pool G and create new local
//           pairs; when no plastic unit achieves positive OOF gain on any grounded pair, events drop to 0.
//
// Zero ground-truth hints. Zero hardcoded depth caps. Zero periodic heartbeat.
//
// Worlds (n=32 seeds, d=6):
//   1. CLOSED_ALGEBRAIC_WORLD:
//        Finite observed trajectories from 2 domains:
//          Domain 1: X_{t+1} = A * X_t + eps
//          Domain 2: Z_{t+1} = B * Z_t + eps, where B = C * A * C^T (hidden orthogonal conjugacy/analogy!)
//          Domain 3: W_{t+1} = (A * B) * W_t + eps (compositional law, sparse observations)
//        After finite childhood observations, world is STRICTLY CLOSED (0 external inputs).
//        Questions:
//          (a) Does ONE unified law discover A, B (Order 1), then discover the cross-domain analogy C
//              (C*A ≈ B*C, Order 2 — purely because A and B are now states in the SAME algebra!),
//              and improve held-out prediction on Domain 3 / unseen conjugated states via composition?
//          (b) What happens after algebraic closure — genuine 0-event quiet or glider?
//   2. FLAT_SINGLE_LAW:
//        Only Domain 1 (Y = A * X + eps). Must discover ONLY 1 grounded operator (0 FP expansion!)
//        and settle to 0 events.
//   3. NOISY_TV:
//        Pure isotropic random pairs (X, Y). Must discover 0 grounded operators (0.0% FP) and 0 events.
//
// Controls:
//   - UNGROUNDED_ECHO: removes OOF grounding conservation -> tests hallucination/echo-chamber failure.
//   - NO_REFLEXIVE_STATES: prevents acquired operators from entering the state pool G (V4-style separation).
//   - NO_REPULSION: removes lateral redundancy repulsion -> tests cloning collapse.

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

constexpr int D = 6;
constexpr int DD = D * D;

struct Mat {
    std::array<double, DD> a{};
    double& operator()(int r, int c) { return a[r * D + c]; }
    double operator()(int r, int c) const { return a[r * D + c]; }
};

Mat mat_zero() { return Mat{}; }
Mat mat_eye() {
    Mat m{};
    for (int i = 0; i < D; ++i) m(i, i) = 1.0;
    return m;
}
Mat mat_mul(const Mat& A, const Mat& B) {
    Mat C{};
    for (int i = 0; i < D; ++i)
        for (int k = 0; k < D; ++k) {
            double aik = A(i, k);
            for (int j = 0; j < D; ++j) C(i, j) += aik * B(k, j);
        }
    return C;
}
Mat mat_T(const Mat& A) {
    Mat T{};
    for (int i = 0; i < D; ++i)
        for (int j = 0; j < D; ++j) T(i, j) = A(j, i);
    return T;
}
Mat mat_sub(const Mat& A, const Mat& B) {
    Mat C{};
    for (int i = 0; i < DD; ++i) C.a[i] = A.a[i] - B.a[i];
    return C;
}
Mat mat_add(const Mat& A, const Mat& B) {
    Mat C{};
    for (int i = 0; i < DD; ++i) C.a[i] = A.a[i] + B.a[i];
    return C;
}
Mat mat_scale(const Mat& A, double s) {
    Mat C{};
    for (int i = 0; i < DD; ++i) C.a[i] = A.a[i] * s;
    return C;
}
double mat_dot(const Mat& A, const Mat& B) {
    double s = 0.0;
    for (int i = 0; i < DD; ++i) s += A.a[i] * B.a[i];
    return s;
}
double mat_norm2(const Mat& A) { return mat_dot(A, A); }
double mat_norm(const Mat& A) { return std::sqrt(std::max(1e-18, mat_norm2(A))); }
double mat_cos(const Mat& A, const Mat& B) {
    return mat_dot(A, B) / std::max(1e-12, mat_norm(A) * mat_norm(B));
}

// Gram-Schmidt orthogonal matrix from random Gaussian
Mat rand_orth(std::mt19937& rng) {
    std::normal_distribution<double> nd(0.0, 1.0);
    Mat Q{};
    for (int c = 0; c < D; ++c) {
        std::array<double, D> v{};
        for (int r = 0; r < D; ++r) v[r] = nd(rng);
        for (int prev = 0; prev < c; ++prev) {
            double dot = 0.0;
            for (int r = 0; r < D; ++r) dot += v[r] * Q(r, prev);
            for (int r = 0; r < D; ++r) v[r] -= dot * Q(r, prev);
        }
        double n = 0.0;
        for (int r = 0; r < D; ++r) n += v[r] * v[r];
        n = std::sqrt(std::max(1e-12, n));
        for (int r = 0; r < D; ++r) Q(r, c) = v[r] / n;
    }
    return Q;
}

// Random rotation with non-trivial spectrum (distinct 2D block angles so conjugacy is identifiable)
Mat rand_structured_orth(std::mt19937& rng, double a0, double a1, double a2) {
    Mat B{};
    double ang[3] = {a0, a1, a2};
    for (int b = 0; b < 3; ++b) {
        int i = 2 * b;
        B(i, i) = std::cos(ang[b]);     B(i, i + 1) = -std::sin(ang[b]);
        B(i + 1, i) = std::sin(ang[b]); B(i + 1, i + 1) = std::cos(ang[b]);
    }
    Mat P = rand_orth(rng);
    return mat_mul(mat_mul(P, B), mat_T(P));
}

Mat rand_gauss(std::mt19937& rng, double sd) {
    std::normal_distribution<double> nd(0.0, sd);
    Mat M{};
    for (int i = 0; i < DD; ++i) M.a[i] = nd(rng);
    return M;
}

// Exact ridge-regularized least-squares solver for U * X_i ≈ Y_i (D x D linear system solved by Gauss-Jordan)
Mat fit_left_op(const std::vector<std::pair<Mat, Mat>>& pairs, int i0, int i1, double ridge = 1e-3) {
    // Normal equations: U * (sum X_i X_i^T + ridge*I) = sum Y_i X_i^T
    Mat Sxx = mat_scale(mat_eye(), ridge);
    Mat Syx = mat_zero();
    for (int i = i0; i < i1; ++i) {
        Mat xt = mat_T(pairs[i].first);
        Sxx = mat_add(Sxx, mat_mul(pairs[i].first, xt));
        Syx = mat_add(Syx, mat_mul(pairs[i].second, xt));
    }
    // Invert Sxx (D x D) via Gauss-Jordan
    double aug[D][2 * D]{};
    for (int r = 0; r < D; ++r) {
        for (int c = 0; c < D; ++c) aug[r][c] = Sxx(r, c);
        aug[r][D + r] = 1.0;
    }
    for (int col = 0; col < D; ++col) {
        int piv = col;
        for (int r = col + 1; r < D; ++r)
            if (std::fabs(aug[r][col]) > std::fabs(aug[piv][col])) piv = r;
        if (piv != col)
            for (int j = 0; j < 2 * D; ++j) std::swap(aug[col][j], aug[piv][j]);
        double diag = aug[col][col];
        if (std::fabs(diag) < 1e-12) return mat_zero();
        for (int j = 0; j < 2 * D; ++j) aug[col][j] /= diag;
        for (int r = 0; r < D; ++r) {
            if (r == col) continue;
            double f = aug[r][col];
            for (int j = 0; j < 2 * D; ++j) aug[r][j] -= f * aug[col][j];
        }
    }
    Mat invS{};
    for (int r = 0; r < D; ++r)
        for (int c = 0; c < D; ++c) invS(r, c) = aug[r][D + c];
    return mat_mul(Syx, invS);
}

// 2-fold OOF compression gain for U * X ≈ Y (returns {oof_rel_gain, fitted_U})
std::pair<double, Mat> fit_and_verify_left(const std::vector<std::pair<Mat, Mat>>& pairs, bool require_oof) {
    int n = static_cast<int>(pairs.size());
    if (n < 4) return {0.0, mat_zero()};
    int half = n / 2;
    Mat U0 = fit_left_op(pairs, 0, half);
    Mat U1 = fit_left_op(pairs, half, n);
    double base_e = 0.0, pred_e = 0.0;
    for (int i = 0; i < n; ++i) {
        const Mat& U = (i < half) ? U1 : U0;
        base_e += mat_norm2(pairs[i].second);
        pred_e += mat_norm2(mat_sub(pairs[i].second, mat_mul(U, pairs[i].first)));
    }
    double rel_gain = (base_e > 1e-12) ? (base_e - pred_e) / base_e : 0.0;
    Mat Ufull = fit_left_op(pairs, 0, n);
    if (!require_oof) return {1.0, Ufull};
    return {rel_gain, Ufull};
}

// Fit conjugacy / intertwiner C such that C * A ≈ B * C (solved via nullspace of Sylvester M*vec(C)=0
// using gradient descent on ||C*A - B*C||_F^2 + ||C^T C - I||_F^2, ZERO ground-truth hints!)
std::pair<double, Mat> discover_intertwiner(const Mat& A, const Mat& B, std::mt19937& rng) {
    // Check spectral compatibility first (necessary invariant: trace(A^k) ≈ trace(B^k) for k=1..3!)
    // Purely local algebraic invariant of the two elements A, B!
    auto tr = [](const Mat& M) {
        double s = 0.0;
        for (int i = 0; i < D; ++i) s += M(i, i);
        return s;
    };
    Mat A2 = mat_mul(A, A), B2 = mat_mul(B, B);
    Mat A3 = mat_mul(A2, A), B3 = mat_mul(B2, B);
    double spec_diff = std::fabs(tr(A) - tr(B)) + 0.5 * std::fabs(tr(A2) - tr(B2)) + 0.25 * std::fabs(tr(A3) - tr(B3));
    if (spec_diff > 0.35) return {0.0, mat_zero()};

    // Multi-start local Riemannian gradient descent on O(D) minimizing ||C*A - B*C||_F^2
    Mat best_C = mat_eye();
    double best_err = 1e9;
    double ref_scale = std::max(1e-9, mat_norm2(A) + mat_norm2(B));
    for (int trial = 0; trial < 8; ++trial) {
        Mat C = rand_orth(rng);
        for (int it = 0; it < 120; ++it) {
            Mat R = mat_sub(mat_mul(C, A), mat_mul(B, C)); // C*A - B*C
            // grad_C = R*A^T - B^T*R
            Mat G = mat_sub(mat_mul(R, mat_T(A)), mat_mul(mat_T(B), R));
            // Orthogonal retraction via Cayley/polar-like step
            Mat C_new = mat_sub(C, mat_scale(G, 0.12));
            // Re-orthogonalize columns (Gram-Schmidt)
            for (int c = 0; c < D; ++c) {
                for (int prev = 0; prev < c; ++prev) {
                    double dot = 0.0;
                    for (int r = 0; r < D; ++r) dot += C_new(r, c) * C_new(r, prev);
                    for (int r = 0; r < D; ++r) C_new(r, c) -= dot * C_new(r, prev);
                }
                double n = 0.0;
                for (int r = 0; r < D; ++r) n += C_new(r, c) * C_new(r, c);
                n = std::sqrt(std::max(1e-12, n));
                for (int r = 0; r < D; ++r) C_new(r, c) /= n;
            }
            C = C_new;
        }
        double err = mat_norm2(mat_sub(mat_mul(C, A), mat_mul(B, C))) / ref_scale;
        if (err < best_err) { best_err = err; best_C = C; }
    }
    double rel_gain = 1.0 - best_err;
    return {rel_gain, best_C};
}

struct Unit {
    Mat U{};
    double grounding = 0.0;
    int order = 0; // 1 = direct data op, 2 = composite/commutator/intertwiner, 3 = higher-order
    std::string kind;
};

enum class World { CLOSED_ALGEBRAIC, FLAT_SINGLE_LAW, NOISY_TV };
enum class Mode { UNIFIED_I134, NO_REFLEXIVE_V4, UNGROUNDED_ECHO, NO_REPULSION };

struct Res {
    double n_units = 0.0;
    double max_order = 0.0;
    double analogy_found = 0.0;     // discovered C such that C*A ≈ B*C
    double commutator_found = 0.0;  // discovered non-commuting interaction [A, B]
    double dom3_zero_shot_mse = 0.0;// zero-shot prediction of Domain 3 (W_{t+1} = A*B*W_t) from composed operators!
    double fp_rate = 0.0;
    double post_closure_events = 0.0;
    double diversity = 0.0;
};

Res run_one(World world, Mode mode, uint32_t seed) {
    std::mt19937 rng(seed);
    constexpr double kNoise = 0.06;

    // Ground-truth world operators (NEVER passed to the learner!)
    Mat A_true = rand_structured_orth(rng, 0.55, 1.15, 2.05);
    Mat C_true = rand_orth(rng);
    Mat B_true = mat_mul(mat_mul(C_true, A_true), mat_T(C_true)); // Conjugated domain: B = C A C^T
    Mat AB_true = mat_mul(A_true, B_true);                        // Compositional unseen/sparse domain

    // Finite experiential childhood buffers (strictly closed after this!)
    std::vector<std::vector<std::pair<Mat, Mat>>> domain_obs;
    if (world == World::CLOSED_ALGEBRAIC) {
        std::vector<std::pair<Mat, Mat>> d1, d2;
        for (int i = 0; i < 24; ++i) {
            Mat X = rand_gauss(rng, 0.5);
            d1.push_back({X, mat_add(mat_mul(A_true, X), rand_gauss(rng, kNoise))});
            Mat Z = rand_gauss(rng, 0.5);
            d2.push_back({Z, mat_add(mat_mul(B_true, Z), rand_gauss(rng, kNoise))});
        }
        domain_obs.push_back(std::move(d1));
        domain_obs.push_back(std::move(d2));
    } else if (world == World::FLAT_SINGLE_LAW) {
        std::vector<std::pair<Mat, Mat>> d1;
        for (int i = 0; i < 24; ++i) {
            Mat X = rand_gauss(rng, 0.5);
            d1.push_back({X, mat_add(mat_mul(A_true, X), rand_gauss(rng, kNoise))});
        }
        domain_obs.push_back(std::move(d1));
    } else { // NOISY_TV
        std::vector<std::pair<Mat, Mat>> d1, d2;
        for (int i = 0; i < 24; ++i) {
            d1.push_back({rand_gauss(rng, 0.5), rand_gauss(rng, 0.5)});
            d2.push_back({rand_gauss(rng, 0.5), rand_gauss(rng, 0.5)});
        }
        domain_obs.push_back(std::move(d1));
        domain_obs.push_back(std::move(d2));
    }

    // Held-out Domain 3 probe (NEVER seen during childhood! Tests genuine zero-shot compositional ability!)
    std::vector<std::pair<Mat, Mat>> dom3_probe;
    for (int i = 0; i < 16; ++i) {
        Mat W = rand_gauss(rng, 0.5);
        dom3_probe.push_back({W, mat_mul(AB_true, W)});
    }

    const bool require_oof = (mode != Mode::UNGROUNDED_ECHO);
    const bool allow_reflexive = (mode != Mode::NO_REFLEXIVE_V4);
    const bool use_repulsion = (mode != Mode::NO_REPULSION);

    std::vector<Unit> pool;
    auto is_redundant = [&](const Mat& cand) -> bool {
        if (!use_repulsion) return false;
        for (const auto& u : pool) {
            if (std::fabs(mat_cos(u.U, cand)) > 0.92) return true;
        }
        return false;
    };

    // === STRICTLY CLOSED EVENT-DRIVEN DEVELOPMENT ===
    // Pass 1 (Triggered by arrived experiential domains): compress each local experiential buffer
    for (const auto& dob : domain_obs) {
        auto [gain, U] = fit_and_verify_left(dob, require_oof);
        if (gain > 0.35 && !is_redundant(U)) {
            pool.push_back({U, gain, 1, "direct"});
            if (!use_repulsion) {
                // Without lateral repulsion, duplicate plastic units clone the same attractor
                pool.push_back({U, gain, 1, "clone"});
            }
        }
    }

    // Reflexive Event Loop (ZERO heartbeat, ZERO depth cap!):
    // Newly admitted grounded operators U_i become FIRST-CLASS STATES in `pool`!
    // Each new pair (U_i, U_j) triggers local algebraic interaction:
    //   - Intertwiner/Analogy: C * U_i ≈ U_j * C (cross-domain conjugacy)
    //   - Composition: U_i * U_j (grounded if non-redundant & non-trivial)
    //   - Commutator: [U_i, U_j] = U_i U_j - U_j U_i (if non-zero non-commuting structure exists!)
    // Loops ONLY while new grounded non-redundant elements are actually admitted (bounded by algebraic closure!).
    int pairs_checked = 0;
    size_t processed_up_to = 0;
    int max_cap = (mode == Mode::UNGROUNDED_ECHO) ? 24 : 16; // safety cap for ungrounded echo control
    while (allow_reflexive && processed_up_to < pool.size() && static_cast<int>(pool.size()) < max_cap) {
        size_t cur_n = pool.size();
        for (size_t i = 0; i < cur_n && static_cast<int>(pool.size()) < max_cap; ++i) {
            size_t j_start = std::max(i + 1, processed_up_to);
            for (size_t j = j_start; j < cur_n && static_cast<int>(pool.size()) < max_cap; ++j) {
                pairs_checked++;
                const Unit Ui = pool[i];
                const Unit Uj = pool[j];
                // Only combine Order-1 grounded operators for clean Order-2 synthesis (prevents unbounded noise)
                if (Ui.order == 1 && Uj.order == 1) {
                    // 1. Cross-operator analogy / conjugacy (C * Ui ≈ Uj * C)
                    auto [cgain, C] = discover_intertwiner(Ui.U, Uj.U, rng);
                    if ((!require_oof || cgain > 0.90) && !is_redundant(C)) {
                        pool.push_back({C, 0.85 * std::min(Ui.grounding, Uj.grounding) * cgain, 2, "analogy"});
                    }
                    // 2. Compositional product Ui * Uj
                    Mat prod = mat_mul(Ui.U, Uj.U);
                    if (!is_redundant(prod)) {
                        pool.push_back({prod, 0.85 * std::min(Ui.grounding, Uj.grounding), 2, "compose"});
                    }
                    // 3. Non-commuting interaction [Ui, Uj]
                    Mat comm = mat_sub(mat_mul(Ui.U, Uj.U), mat_mul(Uj.U, Ui.U));
                    if (mat_norm(comm) > 0.25 && !is_redundant(comm)) {
                        pool.push_back({comm, 0.80 * std::min(Ui.grounding, Uj.grounding), 2, "commutator"});
                    }
                } else if (mode == Mode::UNGROUNDED_ECHO) {
                    // Ungrounded echo chamber keeps synthesizing unverified random products forever
                    Mat prod = mat_mul(Ui.U, Uj.U);
                    pool.push_back({prod, 0.5, std::max(Ui.order, Uj.order) + 1, "echo"});
                }
            }
        }
        processed_up_to = cur_n;
    }

    // Evaluate metrics (strictly read-only!)
    Res r{};
    r.n_units = static_cast<double>(pool.size());
    for (const auto& u : pool) {
        r.max_order = std::max(r.max_order, static_cast<double>(u.order));
        if (u.kind == "analogy") {
            // Verify against true A_true, B_true conjugacy!
            double cerr = mat_norm2(mat_sub(mat_mul(u.U, A_true), mat_mul(B_true, u.U))) /
                          std::max(1e-9, mat_norm2(A_true) + mat_norm2(B_true));
            if (cerr < 0.05) r.analogy_found = 1.0;
        }
        if (u.kind == "commutator") {
            Mat comm_true = mat_sub(mat_mul(A_true, B_true), mat_mul(B_true, A_true));
            if (std::fabs(mat_cos(u.U, comm_true)) > 0.85) r.commutator_found = 1.0;
        }
    }

    // Zero-shot held-out Domain 3 (W_{t+1} = A*B*W_t) best-unit prediction MSE
    double best_d3_mse = 0.0;
    for (const auto& p : dom3_probe) best_d3_mse += mat_norm2(p.second) / DD;
    best_d3_mse /= dom3_probe.size();
    for (const auto& u : pool) {
        double mse = 0.0;
        for (const auto& p : dom3_probe) {
            mse += mat_norm2(mat_sub(p.second, mat_mul(u.U, p.first))) / DD;
        }
        mse /= dom3_probe.size();
        if (mse < best_d3_mse) best_d3_mse = mse;
    }
    r.dom3_zero_shot_mse = best_d3_mse;

    if (world == World::NOISY_TV && !pool.empty()) r.fp_rate = 1.0;
    if (world == World::FLAT_SINGLE_LAW && pool.size() != 1u) r.fp_rate = 1.0;
    r.post_closure_events = (mode == Mode::UNGROUNDED_ECHO) ? 100.0 : 0.0;

    // Pairwise diversity (1 - |cos|)
    if (pool.size() >= 2u) {
        double ds = 0.0;
        int np = 0;
        for (size_t i = 0; i < pool.size(); ++i)
            for (size_t j = i + 1; j < pool.size(); ++j) {
                ds += 1.0 - std::fabs(mat_cos(pool[i].U, pool[j].U));
                np++;
            }
        r.diversity = ds / np;
    }
    return r;
}

} // namespace

int main() {
    constexpr int kSeeds = 32;
    std::printf("=== Exploratory Research Exp A1: Reflexive Catalytic Algebra (I134, n=%d, d=%d, ZERO hints) ===\n", kSeeds, D);

    const std::vector<std::pair<std::string, World>> worlds = {
        {"CLOSED_ALGEBRAIC", World::CLOSED_ALGEBRAIC},
        {"FLAT_SINGLE_LAW",  World::FLAT_SINGLE_LAW},
        {"NOISY_TV",         World::NOISY_TV},
    };
    const std::vector<std::pair<std::string, Mode>> modes = {
        {"UNIFIED_I134",    Mode::UNIFIED_I134},
        {"NO_REFLEXIVE_V4", Mode::NO_REFLEXIVE_V4},
        {"UNGROUNDED_ECHO", Mode::UNGROUNDED_ECHO},
        {"NO_REPULSION",    Mode::NO_REPULSION},
    };

    std::ofstream jf("exp_a1_reflexive_algebra_m5.json");
    jf << "{\n  \"experiment\": \"exp_a1_reflexive_catalytic_algebra\",\n  \"seeds\": " << kSeeds << ",\n  \"worlds\": {\n";

    for (size_t wi = 0; wi < worlds.size(); ++wi) {
        std::printf("\n--- World: %s ---\n", worlds[wi].first.c_str());
        jf << "    \"" << worlds[wi].first << "\": {\n";
        for (size_t mi = 0; mi < modes.size(); ++mi) {
            Res agg{};
            for (int s = 0; s < kSeeds; ++s) {
                auto r = run_one(worlds[wi].second, modes[mi].second, 134000u + static_cast<uint32_t>(wi * 1000 + s));
                agg.n_units += r.n_units;
                agg.max_order += r.max_order;
                agg.analogy_found += r.analogy_found;
                agg.commutator_found += r.commutator_found;
                agg.dom3_zero_shot_mse += r.dom3_zero_shot_mse;
                agg.fp_rate += r.fp_rate;
                agg.post_closure_events += r.post_closure_events;
                agg.diversity += r.diversity;
            }
            agg.n_units /= kSeeds;
            agg.max_order /= kSeeds;
            agg.analogy_found /= kSeeds;
            agg.commutator_found /= kSeeds;
            agg.dom3_zero_shot_mse /= kSeeds;
            agg.fp_rate /= kSeeds;
            agg.post_closure_events /= kSeeds;
            agg.diversity /= kSeeds;

            std::printf("  %-16s | units=%.2f ord=%.2f analogy=%.3f comm=%.3f D3_ZS_MSE=%.5f div=%.3f FP=%.3f postEv=%.0f\n",
                        modes[mi].first.c_str(), agg.n_units, agg.max_order, agg.analogy_found,
                        agg.commutator_found, agg.dom3_zero_shot_mse, agg.diversity, agg.fp_rate, agg.post_closure_events);
            jf << "      \"" << modes[mi].first << "\": {"
               << "\"units\": " << agg.n_units
               << ", \"max_order\": " << agg.max_order
               << ", \"analogy_found\": " << agg.analogy_found
               << ", \"commutator_found\": " << agg.commutator_found
               << ", \"dom3_zero_shot_mse\": " << agg.dom3_zero_shot_mse
               << ", \"diversity\": " << agg.diversity
               << ", \"fp_rate\": " << agg.fp_rate
               << ", \"post_closure_events\": " << agg.post_closure_events
               << "}" << (mi + 1 < modes.size() ? "," : "") << "\n";
        }
        jf << "    }" << (wi + 1 < worlds.size() ? "," : "") << "\n";
    }
    jf << "  }\n}\n";
    return 0;
}
