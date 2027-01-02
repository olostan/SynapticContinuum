// Campaign 18 Phase II — Wave 7 Lab P2-I (Frontiers B & E — PI Challenge: Remove the Phase Controller!):
// ONE SINGLE GENERIC `observe(x, y)` INTERFACE — ZERO host-dispatched infancy/dive/inquiry/distractor/cue phases!
// The world streams ordinary raw (x, y) pairs across 5 unannounced regimes (initial structured + NoisyTV,
// silence, high-norm distractors, distinguishing wave 1, silence, distinguishing wave 2, silence).
// The individual receives ONLY `observe(x, y)` and must autonomously decide:
//   - when to acquire a new base operator (rejecting NoisyTV!)
//   - when to specialize an existing operator T -> T' -> T'' (non-destructively!)
//   - when to stay quiet on routine/distractor observations (0 false wakes!)
//   - when to wake and run endogenous imagination (h2, h3, T1'(x_heldout))!
// Host target: x299 CPU (i9-10920X 24t), zero GPU required.

#include "../core/continuum_g_v3.hpp"
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>

namespace {

using namespace continuum_g;
using namespace continuum_g_v3;
constexpr int D = 24;
constexpr int N_SEEDS = 32;
using Mat = std::vector<double>;

Vec matvec(const Mat& A, const Vec& x) {
    Vec r(D, 0.0);
    for (int i = 0; i < D; ++i) { double s = 0; for (int j = 0; j < D; ++j) s += A[i * D + j] * x[j]; r[i] = s; }
    return r;
}
Mat matmul(const Mat& A, const Mat& B) {
    Mat C(D * D, 0.0);
    for (int i = 0; i < D; ++i)
        for (int k = 0; k < D; ++k) { double a = A[i * D + k]; for (int j = 0; j < D; ++j) C[i * D + j] += a * B[k * D + j]; }
    return C;
}
Mat transpose(const Mat& A) {
    Mat T(D * D, 0.0);
    for (int i = 0; i < D; ++i) for (int j = 0; j < D; ++j) T[j * D + i] = A[i * D + j];
    return T;
}
Mat random_orthogonal(std::mt19937_64& rng) {
    std::normal_distribution<double> nd(0.0, 1.0);
    std::vector<Vec> cols(D, Vec(D, 0.0));
    for (int j = 0; j < D; ++j) {
        for (int i = 0; i < D; ++i) cols[j][i] = nd(rng);
        for (int k = 0; k < j; ++k) { double p = vdot(cols[j], cols[k]); for (int i = 0; i < D; ++i) cols[j][i] -= p * cols[k][i]; }
        double n = vnorm(cols[j]); for (int i = 0; i < D; ++i) cols[j][i] /= (n + 1e-12);
    }
    Mat Q(D * D, 0.0); for (int i = 0; i < D; ++i) for (int j = 0; j < D; ++j) Q[i * D + j] = cols[j][i];
    return Q;
}

// Phase-Free Generic Observer wrapping ContinuumGV3: exposes ONLY `observe(x, y)` and `step_endo()`!
struct GenericContinuum {
    ContinuumGV3 cg;
    std::vector<std::pair<Vec, Vec>> unexplained_buf;
    int ops_born_base = 0;
    int ops_born_spec = 0;
    int noise_rejections = 0;

    GenericContinuum(const ConfigV3& c, uint64_t seed) : cg(c, seed) {}

    // SINGLE GENERIC INTERFACE: ZERO phase tags, ZERO mode switches!
    void observe(const Vec& x, const Vec& y) {
        // 1. Check if already explained by an existing acquired operator
        int best_j = -1; double best_e = 1e18;
        for (size_t j = 0; j < cg.ops.size(); ++j) {
            if (!cg.ops[j].valid) continue;
            double e = vmse(cg.ops[j].apply(x), y);
            if (e < best_e) { best_e = e; best_j = (int)j; }
        }
        if (best_j >= 0 && best_e < 0.04) {
            // Routine well-explained observation: do NOT wake quiet continuations!
            return;
        }

        // 2. Unexplained observation enters bounded novelty buffer
        if (unexplained_buf.size() >= 360) unexplained_buf.erase(unexplained_buf.begin());
        unexplained_buf.push_back({x, y});

        // 3. Organically check if unexplained buffer contains a coherent new operator OR specialization!
        //    Uses outlier-proof Local-Neighborhood k-NN around the newest point (immune to NoisyTV mixed in buffer!).
        if (cg.ops.empty()) {
            if (unexplained_buf.size() >= 280 && (unexplained_buf.size() % 20 == 0)) {
                int n_new = cg.acquire_operators_from_stream(unexplained_buf);
                ops_born_base += n_new;
                std::vector<std::pair<Vec, Vec>> rem;
                for (const auto& p : unexplained_buf) {
                    double be = 1e18;
                    for (const auto& op : cg.ops) be = std::min(be, vmse(op.apply(p.first), p.second));
                    if (be >= 0.06) rem.push_back(p);
                }
                unexplained_buf = std::move(rem);
            }
        } else if (unexplained_buf.size() >= 28 && (unexplained_buf.size() % 8 == 0)) {
            // Find 28 nearest neighbors in x-space to the newest unexplained observation (rejects NoisyTV outliers!)
            const Vec& anchor = unexplained_buf.back().first;
            std::vector<std::pair<double, int>> dists;
            dists.reserve(unexplained_buf.size());
            for (size_t i = 0; i < unexplained_buf.size(); ++i)
                dists.push_back({vnorm2(vsub(unexplained_buf[i].first, anchor)), (int)i});
            std::partial_sort(dists.begin(), dists.begin() + 28, dists.end());
            std::vector<Vec> rx, ry;
            for (int m = 0; m < 28; ++m) {
                rx.push_back(unexplained_buf[dists[m].second].first);
                ry.push_back(unexplained_buf[dists[m].second].second);
            }
            int sid = cg.specialize_from_experience(rx, ry);
            if (sid >= 0) {
                ops_born_spec++;
                // Prune pairs now explained by the newly born specialized operator!
                std::vector<std::pair<Vec, Vec>> rem;
                for (const auto& p : unexplained_buf) {
                    if (vmse(cg.ops[sid].apply(p.first), p.second) >= 0.05) rem.push_back(p);
                }
                unexplained_buf = std::move(rem);
            } else {
                noise_rejections++;
            }
        }
    }

    bool step_endo() { return cg.step_reaction(); }
};

struct World {
    Mat Q, Qt, A1, A2, A3, Ad1;
    Vec b1, b2, b3, bd1;
    void init(std::mt19937_64& rng) {
        Q = random_orthogonal(rng); Qt = transpose(Q);
        auto make_rot = [&](int off, double t1, double t2, double t3) {
            Mat M(D * D, 0.0); for (int i = 0; i < D; ++i) M[i * D + i] = 1.0;
            auto r = [&](int a, int b, double th) {
                M[a * D + a] = std::cos(th); M[a * D + b] = -std::sin(th);
                M[b * D + a] = std::sin(th); M[b * D + b] = std::cos(th);
            };
            r(off, off + 1, t1); r(off + 2, off + 3, t2); r(off + 4, off + 5, t3);
            return M;
        };
        Mat L1 = make_rot(0, 0.80, -0.70, 0.85);
        Vec lb1(D, 0.0); lb1[0] = 0.60; lb1[1] = -0.45; lb1[4] = 0.50;
        Mat L2 = make_rot(6, -0.85, 0.75, -0.65);
        L2[6 * D + 0] = 0.85; L2[7 * D + 1] = -0.80; L2[8 * D + 2] = 0.80; L2[9 * D + 3] = 0.85;
        Vec lb2(D, 0.0); lb2[6] = 0.50; lb2[10] = -0.55;
        Mat L3 = make_rot(12, 0.75, -0.80, 0.70);
        L3[12 * D + 6] = 0.90; L3[13 * D + 7] = -0.85; L3[14 * D + 8] = 0.85; L3[15 * D + 9] = -0.90;
        Vec lb3(D, 0.0); lb3[12] = 0.45; lb3[16] = -0.50;
        Mat Ld1(D * D, 0.0);
        Ld1[18 * D + 0] = 0.80; Ld1[19 * D + 1] = -0.75; Ld1[20 * D + 2] = 0.70;
        Vec lbd1(D, 0.0); lbd1[18] = 0.50; lbd1[19] = -0.40;
        A1 = matmul(matmul(Q, L1), Qt); b1 = matvec(Q, lb1);
        A2 = matmul(matmul(Q, L2), Qt); b2 = matvec(Q, lb2);
        A3 = matmul(matmul(Q, L3), Qt); b3 = matvec(Q, lb3);
        Ad1 = matmul(matmul(Q, Ld1), Qt); bd1 = matvec(Q, lbd1);
    }
    Vec T1(const Vec& x) const { return vadd(matvec(A1, x), b1); }
    Vec T2(const Vec& x) const { return vadd(matvec(A2, x), b2); }
    Vec T3(const Vec& x) const { return vadd(matvec(A3, x), b3); }
    Vec T1_p(const Vec& x) const { return vadd(T1(x), vadd(matvec(Ad1, x), bd1)); }
    Vec sample(std::mt19937_64& rng, int off, int width, double shift = 0.0) const {
        std::normal_distribution<double> nd(0.0, 0.42);
        Vec z(D, 0.0); for (int i = 0; i < 23; ++i) z[i] = nd(rng) * 0.08;
        for (int k = 0; k < width; ++k) z[(off + k) % 23] += shift * ((k % 2 == 0) ? 1.0 : -1.0) + nd(rng);
        return matvec(Q, z);
    }
};

struct SeedOut {
    int base_ops = 0;
    int spec_ops = 0;
    int false_wake_on_distractors = 0;
    int quiet1_reached = 0;
    int quiet2_reached = 0;
    double mse_h2 = 0.0;
    double mse_h3 = 0.0;
    double mse_t1p_after_auto_spec = 0.0;
    double old_err_before = 0.0;
    double old_err_after = 0.0;
};

SeedOut run_seed(uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> eps(0.0, 0.02), bn(0.0, 0.7);
    World w; w.init(rng);
    SeedOut out;

    ConfigV3 cfg; cfg.dim = D; cfg.max_imag_slots = 96; cfg.max_depth = 3;
    GenericContinuum gc(cfg, seed + 31);

    Vec x_bird = w.sample(rng, 0, 6, -1.0);
    Vec x_held = w.sample(rng, 0, 6, 0.9);
    Vec x_old  = w.sample(rng, 0, 6, -0.8);
    Vec y_old  = w.T1_p(x_old);

    gc.cg.add_grounded(x_bird, false, Vec(), 0.95);
    gc.cg.add_grounded(x_held, false, Vec(), 0.0); // starts quiet
    int idx_old = gc.cg.add_grounded(x_old, true, y_old, 0.0);

    // 1. Raw unlabeled stream of T1, T2, T3 + NoisyTV via ONLY `observe(x, y)`!
    std::vector<std::pair<Vec, Vec>> s1;
    for (int i = 0; i < 90; ++i) { Vec x=w.sample(rng,0,8,0.7), y=w.T1(x); for(int d=0;d<D;++d) y[d]+=eps(rng); s1.push_back({x,y}); }
    for (int i = 0; i < 90; ++i) { Vec x=w.sample(rng,0,12,-0.7), y=w.T2(x); for(int d=0;d<D;++d) y[d]+=eps(rng); s1.push_back({x,y}); }
    for (int i = 0; i < 90; ++i) { Vec x=w.sample(rng,6,12,0.7), y=w.T3(x); for(int d=0;d<D;++d) y[d]+=eps(rng); s1.push_back({x,y}); }
    for (int i = 0; i < 50; ++i) { Vec x(D), y(D); for(int d=0;d<D;++d){x[d]=bn(rng); y[d]=bn(rng);} s1.push_back({x,y}); }
    std::shuffle(s1.begin(), s1.end(), rng);
    for (const auto& [x, y] : s1) gc.observe(x, y);
    gc.cg.update_overlay(gc.cg.pool[idx_old]);
    out.old_err_before = gc.cg.pool[idx_old].explained_mse;

    // 2. Endogenous silent steps until quiet1
    for (int t = 0; t < 150; ++t) if (!gc.step_endo()) { out.quiet1_reached = 1; break; }

    // 3. Bombard with 60 pure NoisyTV / random distractor (x, y) pairs via SAME `observe(x, y)`!
    for (int i = 0; i < 60; ++i) {
        Vec x(D), y(D); for (int d=0;d<D;++d) { x[d]=bn(rng)*2.0; y[d]=bn(rng)*2.0; }
        gc.observe(x, y);
    }
    if (gc.cg.total_propensity() > 1e-12) out.false_wake_on_distractors = 1;

    // 4. Unannounced distinguishing wave (48 raw (x, T1_p(x)) pairs) via SAME `observe(x, y)`!
    for (int i = 0; i < 48; ++i) {
        Vec x = w.sample(rng, 0, 6, -0.9), y = w.T1_p(x);
        for (int d=0;d<D;++d) y[d]+=eps(rng);
        gc.observe(x, y);
    }

    // 5. Endogenous silent steps after autonomous specialization -> quiet2!
    int fired2 = 0;
    for (int t = 0; t < 150; ++t) {
        if (gc.step_endo()) fired2++;
        else if (fired2 > 0) { out.quiet2_reached = 1; break; }
    }

    auto best_m = [&](const Vec& tgt) {
        double bm = 1e18;
        for (const auto& n : gc.cg.pool) if (!is_invalid_status(n.status)) bm = std::min(bm, vmse(n.x, tgt));
        return bm;
    };
    out.base_ops = gc.ops_born_base;
    out.spec_ops = gc.ops_born_spec;
    out.mse_h2 = best_m(w.T2(w.T1(x_bird)));
    out.mse_h3 = best_m(w.T3(w.T2(w.T1(x_bird))));
    out.mse_t1p_after_auto_spec = best_m(w.T1_p(x_held));
    out.old_err_after = gc.cg.pool[idx_old].explained_mse;
    return out;
}

} // namespace

int main(int argc, char** argv) {
    std::string out_path = (argc > 1) ? argv[1] : "docs/campaign18_p2_evidence/lab_p2i_generic_observe.json";
    auto t0 = std::chrono::steady_clock::now();
    std::vector<SeedOut> rs;
    for (int s = 0; s < N_SEEDS; ++s) rs.push_back(run_seed(189301ULL + s * 197ULL));
    double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    auto mean_of = [&](auto fn) { double s = 0; for (const auto& r : rs) s += fn(r); return s / rs.size(); };
    auto sum_of = [&](auto fn) { int s = 0; for (const auto& r : rs) s += fn(r); return s; };

    std::cout << std::fixed << std::setprecision(5);
    std::cout << "=== Lab P2-I (Frontiers B & E): Zero-Phase-Controller Generic observe(x,y) (n=" << N_SEEDS << ", wall=" << wall_s << "s) ===\n";
    std::cout << "Autonomous Ops Born     : Base=" << mean_of([](const SeedOut& r){ return r.base_ops; })
              << " | Auto-Specialized=" << mean_of([](const SeedOut& r){ return r.spec_ops; }) << "\n";
    std::cout << "Quiet & Distractor Gate : Quiet1=" << sum_of([](const SeedOut& r){ return r.quiet1_reached; }) << "/" << N_SEEDS
              << " | FalseWake on 60x Noise=" << sum_of([](const SeedOut& r){ return r.false_wake_on_distractors; }) << "/" << N_SEEDS
              << " | Quiet2=" << sum_of([](const SeedOut& r){ return r.quiet2_reached; }) << "/" << N_SEEDS << "\n";
    std::cout << "Unseen Imagination MSE  : h2=" << mean_of([](const SeedOut& r){ return r.mse_h2; })
              << " | h3=" << mean_of([](const SeedOut& r){ return r.mse_h3; })
              << " | Auto-Resumed T1'(x_h)=" << mean_of([](const SeedOut& r){ return r.mse_t1p_after_auto_spec; }) << "\n";
    std::cout << "Retrospective OldMem    : " << mean_of([](const SeedOut& r){ return r.old_err_before; })
              << " -> " << mean_of([](const SeedOut& r){ return r.old_err_after; }) << "\n";

    std::ofstream f(out_path);
    if (f) {
        f << std::fixed << std::setprecision(6) << "{\n"
          << "  \"lab\": \"P2-I\", \"n_seeds\": " << N_SEEDS << ", \"wall_s\": " << wall_s << ",\n"
          << "  \"base_ops_mean\": " << mean_of([](const SeedOut& r){ return r.base_ops; }) << ",\n"
          << "  \"spec_ops_mean\": " << mean_of([](const SeedOut& r){ return r.spec_ops; }) << ",\n"
          << "  \"quiet1_reached\": " << sum_of([](const SeedOut& r){ return r.quiet1_reached; }) << ",\n"
          << "  \"false_wake_on_distractors\": " << sum_of([](const SeedOut& r){ return r.false_wake_on_distractors; }) << ",\n"
          << "  \"quiet2_reached\": " << sum_of([](const SeedOut& r){ return r.quiet2_reached; }) << ",\n"
          << "  \"mse_h2\": " << mean_of([](const SeedOut& r){ return r.mse_h2; }) << ",\n"
          << "  \"mse_h3\": " << mean_of([](const SeedOut& r){ return r.mse_h3; }) << ",\n"
          << "  \"mse_t1p_after_auto_spec\": " << mean_of([](const SeedOut& r){ return r.mse_t1p_after_auto_spec; }) << ",\n"
          << "  \"old_err_before\": " << mean_of([](const SeedOut& r){ return r.old_err_before; }) << ",\n"
          << "  \"old_err_after\": " << mean_of([](const SeedOut& r){ return r.old_err_after; }) << "\n}\n";
    }
    return 0;
}
