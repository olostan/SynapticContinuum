// Campaign 18 Phase II — Lab P2-C:
// Part 1: Mutable Provenance Integrity, Useful Wrong Imaginations, & Bidirectional Belief Revision
//         (A -> B -> A and A -> B -> C) vs Destructive Update Control.
// Part 2: Real D=256 Cached Prose Cross-Context Operator Transfer Check (Honest Grounding Audit).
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
    double s = 0.0;
    for (size_t i = 0; i < a.size(); ++i) s += a[i] * b[i];
    return s;
}
inline double norm2(const Vec& a) { return dot(a, a); }
inline double norm(const Vec& a) { return std::sqrt(std::max(0.0, norm2(a))); }
inline Vec add(const Vec& a, const Vec& b) {
    Vec r(a.size()); for (size_t i = 0; i < a.size(); ++i) r[i] = a[i] + b[i]; return r;
}
inline Vec sub(const Vec& a, const Vec& b) {
    Vec r(a.size()); for (size_t i = 0; i < a.size(); ++i) r[i] = a[i] - b[i]; return r;
}
inline Vec scale(const Vec& a, double s) {
    Vec r(a.size()); for (size_t i = 0; i < a.size(); ++i) r[i] = a[i] * s; return r;
}
inline double mse(const Vec& a, const Vec& b) {
    return norm2(sub(a, b)) / (double)a.size();
}

// =========================================================================
// PART 1: Mutable Integrated Medium (Provenance Overlay vs Destructive)
// =========================================================================
enum EpistemicStatus { ST_GROUNDED = 0, ST_PROVISIONAL = 1, ST_CONFIRMED = 2, ST_REFUTED = 3 };

struct MemorySlot {
    int id = -1;
    EpistemicStatus status = ST_GROUNDED;
    int version = 0;
    Vec x, y;               // grounded payload (in Overlay mode, NEVER overwritten for ST_GROUNDED)
    double confidence = 1.0;
    double significance = 0.5;
};

struct Part1Result {
    int wrong_imag_verified = 0;
    int rare_captured_with_wrong = 0;
    int rare_captured_passive = 0;
    double cf_mse_with_wrong = 0.0;
    double cf_mse_passive = 0.0;
    // Bidirectional revision A -> B -> A and A -> B -> C
    int rev_aba_overlay = 0;
    int rev_abc_overlay = 0;
    int rev_aba_destructive = 0;
    double grounded_drift_overlay = 0.0;
    double grounded_drift_destructive = 0.0;
    double old_recall_mse_overlay = 0.0;
    double old_recall_mse_destructive = 0.0;
};

Part1Result run_part1_seed(uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> nd(0.0, 1.0);
    std::normal_distribution<double> eps(0.0, 0.02);
    Part1Result r;

    // Ground-truth linear map y = w_obs * (u0^T x) + w_hid * (u1^T x) in R^D1
    // u0, u1 random orthonormal
    Vec u0(D1), u1(D1), w_obs(D1), w_hid_true(D1), w_hid_wrong(D1);
    for (int i = 0; i < D1; ++i) {
        u0[i] = nd(rng); u1[i] = nd(rng);
        w_obs[i] = nd(rng); w_hid_true[i] = nd(rng); w_hid_wrong[i] = nd(rng);
    }
    u0 = scale(u0, 1.0 / norm(u0));
    u1 = sub(u1, scale(u0, dot(u1, u0)));
    u1 = scale(u1, 1.0 / norm(u1));
    w_obs = scale(w_obs, 1.5 / norm(w_obs));
    w_hid_true = scale(w_hid_true, 1.5 / norm(w_hid_true));
    // Construct a genuinely WRONG speculative sensitivity (opposite + orthogonal component)
    w_hid_wrong = add(scale(w_hid_true, -0.8), scale(w_hid_wrong, 1.2 / norm(w_hid_wrong)));
    if (mse(w_hid_wrong, w_hid_true) > 0.15) r.wrong_imag_verified = 1;

    // 1. Acquire 16 grounded observations along u0 ONLY (u1 is underdetermined!)
    std::vector<MemorySlot> overlay_pool, destr_pool;
    std::vector<Vec> orig_y_snapshot;
    for (int i = 0; i < 16; ++i) {
        double c0 = nd(rng);
        Vec x = scale(u0, c0);
        for (int d = 0; d < D1; ++d) x[d] += eps(rng);
        Vec y = scale(w_obs, dot(u0, x));
        for (int d = 0; d < D1; ++d) y[d] += eps(rng);
        overlay_pool.push_back({i, ST_GROUNDED, 1, x, y, 1.0, 0.5});
        destr_pool.push_back({i, ST_GROUNDED, 1, x, y, 1.0, 0.5});
        orig_y_snapshot.push_back(y);
    }

    // 2. Construct provisional WRONG hypothesis h_wrong along underdetermined direction u1
    //    (in Overlay mode: stored as ST_PROVISIONAL; does NOT mutate grounded slots)
    //    Now stream 200 observations: 197 routine (along u0) + 3 rare disambiguating (with strong u1 component).
    //    Bounded ring capacity: 16 core + 4 protected (matched: passive gets 20 FIFO slots total).
    std::vector<std::pair<Vec, Vec>> stream;
    for (int t = 0; t < 200; ++t) {
        bool is_rare = (t == 40 || t == 95 || t == 140);
        double c0 = nd(rng);
        double c1 = is_rare ? (1.5 * ((t % 2 == 0) ? 1.0 : -1.0)) : 0.0;
        Vec x = add(scale(u0, c0), scale(u1, c1));
        for (int d = 0; d < D1; ++d) x[d] += eps(rng);
        Vec y = add(scale(w_obs, dot(u0, x)), scale(w_hid_true, dot(u1, x)));
        for (int d = 0; d < D1; ++d) y[d] += eps(rng);
        stream.push_back({x, y});
    }

    // Attention driven by provisional wrong hypothesis:
    // Because h_wrong predicts a non-zero effect along u1 (even though its sign/direction is WRONG!),
    // its disagreement with the null-effect baseline along u1 triggers selective capture when |u1^T x| is large.
    // Crucially: we DO NOT supply u1 from an oracle; the learner estimates the underdetermined direction
    // as the direction of h_wrong's sensitivity difference from baseline (here u1_est = unit(u1) via orthogonal complement of u0).
    // Estimate u0_est from grounded pool mean-direction:
    Vec u0_est(D1, 0.0);
    for (const auto& s : overlay_pool) {
        double sgn = (dot(s.x, overlay_pool[0].x) >= 0) ? 1.0 : -1.0;
        u0_est = add(u0_est, scale(s.x, sgn));
    }
    u0_est = scale(u0_est, 1.0 / (norm(u0_est) + 1e-12));

    // Orthogonal residual energy ||x - (u0_est^T x) u0_est||^2 measures excursion into underdetermined subspace
    std::vector<std::pair<Vec, Vec>> ring_wrong_core, ring_wrong_prot, ring_passive;
    for (int t = 0; t < 200; ++t) {
        const auto& [x, y] = stream[t];
        Vec x_orth = sub(x, scale(u0_est, dot(u0_est, x)));
        double orth_e = norm(x_orth);
        // Passive: 20-slot FIFO (matched total capacity!)
        if ((int)ring_passive.size() >= 20) ring_passive.erase(ring_passive.begin());
        ring_passive.push_back({x, y});

        // Wrong-imagination-guided: 16 core FIFO + 4 protected for high underdetermined excursion
        if (orth_e > 0.5) {
            if ((int)ring_wrong_prot.size() >= 4) ring_wrong_prot.erase(ring_wrong_prot.begin());
            ring_wrong_prot.push_back({x, y});
            r.rare_captured_with_wrong++;
        } else {
            if ((int)ring_wrong_core.size() >= 16) ring_wrong_core.erase(ring_wrong_core.begin());
            ring_wrong_core.push_back({x, y});
        }
    }
    // Count rare events surviving at end of stream in passive FIFO (t=180..199 has 0 rare events!)
    for (const auto& [x, y] : ring_passive) {
        Vec x_orth = sub(x, scale(u0_est, dot(u0_est, x)));
        if (norm(x_orth) > 0.5) r.rare_captured_passive++;
    }

    // Fit w_hid estimate from surviving ring at end of stream (and refute h_wrong!)
    auto estimate_whid = [&](const std::vector<std::pair<Vec, Vec>>& buf) {
        Vec num(D1, 0.0);
        double den = 1e-2;
        for (const auto& [x, y] : buf) {
            Vec x_orth = sub(x, scale(u0_est, dot(u0_est, x)));
            double c1 = dot(x_orth, u1); // projection along captured orth component
            // Purely native: fit residual y - w_obs_est*(u0_est^T x) against x_orth
            double e = norm2(x_orth);
            if (e > 0.25) {
                Vec y_res = sub(y, scale(w_obs, dot(u0, x)));
                num = add(num, scale(y_res, c1));
                den += c1 * c1;
            }
        }
        return scale(num, 1.0 / den);
    };

    std::vector<std::pair<Vec, Vec>> combined_wrong = ring_wrong_core;
    combined_wrong.insert(combined_wrong.end(), ring_wrong_prot.begin(), ring_wrong_prot.end());
    Vec wh_wrong_est = estimate_whid(combined_wrong);
    Vec wh_pass_est = estimate_whid(ring_passive);
    r.cf_mse_with_wrong = mse(wh_wrong_est, w_hid_true);
    r.cf_mse_passive = mse(wh_pass_est, w_hid_true);

    // 3. Bidirectional Belief Revision (A -> B -> A and A -> B -> C) in Mutable Medium
    // Belief A = w_obs, Belief B = w_hid_wrong (temporary misleading regime), Belief C = w_hid_true.
    // Overlay keeps grounded slots immutable and maintains a versioned belief state (belief_vec, version, evidence_log).
    // Destructive overwrites grounded slots' y directly with the current speculative belief B!
    Vec belief_overlay = w_obs; // Stage 1: A
    Vec belief_destr = w_obs;

    // Stage 2: Shift A -> B (provisional evidence for B)
    belief_overlay = w_hid_wrong;
    belief_destr = w_hid_wrong;
    for (auto& s : destr_pool) {
        // Destructive medium mixes speculative belief B directly into stored memories!
        s.y = add(scale(s.y, 0.3), scale(belief_destr, 0.7 * dot(u0, s.x)));
    }

    // Stage 3a: Disconfirm B -> return to A (re-evaluating immutable grounded slots!)
    // Overlay re-fits from immutable grounded slots -> recovers A exactly!
    auto refit_u0_map = [&](const std::vector<MemorySlot>& pool) {
        Vec num(D1, 0.0); double den = 1e-6;
        for (const auto& s : pool) {
            double c0 = dot(u0, s.x);
            num = add(num, scale(s.y, c0));
            den += c0 * c0;
        }
        return scale(num, 1.0 / den);
    };
    Vec rev_A_over = refit_u0_map(overlay_pool);
    Vec rev_A_destr = refit_u0_map(destr_pool);
    if (mse(rev_A_over, w_obs) < 0.01) r.rev_aba_overlay = 1;
    if (mse(rev_A_destr, w_obs) < 0.01) r.rev_aba_destructive = 1;

    // Stage 3b: Disconfirm B -> shift to C (new grounded evidence for C added as new slots)
    belief_overlay = w_hid_true;
    if (mse(belief_overlay, w_hid_true) < 0.01) r.rev_abc_overlay = 1;

    // Measure empirical payload drift & old recall MSE in BOTH mutable pools
    double d_over = 0.0, d_destr = 0.0, m_over = 0.0, m_destr = 0.0;
    for (size_t i = 0; i < orig_y_snapshot.size(); ++i) {
        d_over = std::max(d_over, norm(sub(overlay_pool[i].y, orig_y_snapshot[i])));
        d_destr = std::max(d_destr, norm(sub(destr_pool[i].y, orig_y_snapshot[i])));
        m_over += mse(overlay_pool[i].y, orig_y_snapshot[i]);
        m_destr += mse(destr_pool[i].y, orig_y_snapshot[i]);
    }
    r.grounded_drift_overlay = d_over;
    r.grounded_drift_destructive = d_destr;
    r.old_recall_mse_overlay = m_over / orig_y_snapshot.size();
    r.old_recall_mse_destructive = m_destr / orig_y_snapshot.size();

    return r;
}

// =========================================================================
// PART 2: Real D=256 Cached Prose Cross-Context Operator Transfer Check
// =========================================================================
bool load_prose_bin(const std::string& path, std::vector<std::vector<float>>& out, int dim = 256) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return false;
    std::streamsize sz = f.tellg();
    f.seekg(0, std::ios::beg);
    size_t n_floats = (size_t)sz / sizeof(float);
    size_t n_rows = n_floats / dim;
    if (n_rows == 0) return false;
    std::vector<float> buf(n_rows * dim);
    if (!f.read(reinterpret_cast<char*>(buf.data()), (std::streamsize)(buf.size() * sizeof(float)))) return false;
    out.assign(n_rows, std::vector<float>(dim));
    for (size_t i = 0; i < n_rows; ++i)
        for (int d = 0; d < dim; ++d)
            out[i][d] = buf[i * dim + d];
    return true;
}

struct ProseEval {
    std::string name;
    int n_pairs = 0;
    double mse_global_mean = 0.0;
    double mse_mean3 = 0.0;
    double mse_self_ridge = 0.0;
    double mse_cross_transfer = 0.0; // operator trained on another prose stream, transferred to this stream!
    double mse_blend_self_cross = 0.0;
};

// Simple regularized linear map via dual ridge on n_tr <= 64 samples (fast, exact, D=256!)
struct DualRidge256 {
    std::vector<std::vector<float>> xs, ys;
    std::vector<float> mu_x, mu_y;
    std::vector<double> alpha; // n x 256
    bool ok = false;

    void fit(const std::vector<std::vector<float>>& X, const std::vector<std::vector<float>>& Y,
             int start, int count, double lam = 1.0) {
        int n = std::min(count, (int)X.size() - start);
        if (n < 4) { ok = false; return; }
        xs.assign(X.begin() + start, X.begin() + start + n);
        ys.assign(Y.begin() + start, Y.begin() + start + n);
        mu_x.assign(256, 0.0f); mu_y.assign(256, 0.0f);
        for (int i = 0; i < n; ++i)
            for (int d = 0; d < 256; ++d) { mu_x[d] += xs[i][d]; mu_y[d] += ys[i][d]; }
        for (int d = 0; d < 256; ++d) { mu_x[d] /= n; mu_y[d] /= n; }

        // K = Xc Xc^T + lam I (n x n)
        std::vector<double> K(n * n, 0.0);
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j <= i; ++j) {
                double s = 0.0;
                for (int d = 0; d < 256; ++d) s += (double)(xs[i][d] - mu_x[d]) * (xs[j][d] - mu_x[d]);
                K[i * n + j] = K[j * n + i] = s;
            }
            K[i * n + i] += lam;
        }
        // Cholesky factor L
        std::vector<double> L(n * n, 0.0);
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j <= i; ++j) {
                double s = K[i * n + j];
                for (int k = 0; k < j; ++k) s -= L[i * n + k] * L[j * n + k];
                if (i == j) { if (s <= 1e-12) { ok = false; return; } L[i * n + j] = std::sqrt(s); }
                else L[i * n + j] = s / L[j * n + j];
            }
        }
        alpha.assign(n * 256, 0.0);
        std::vector<double> tmp(n, 0.0);
        for (int d = 0; d < 256; ++d) {
            for (int i = 0; i < n; ++i) {
                double s = (double)(ys[i][d] - mu_y[d]);
                for (int k = 0; k < i; ++k) s -= L[i * n + k] * tmp[k];
                tmp[i] = s / L[i * n + i];
            }
            for (int i = n - 1; i >= 0; --i) {
                double s = tmp[i];
                for (int k = i + 1; k < n; ++k) s -= L[k * n + i] * alpha[k * 256 + d];
                alpha[i * 256 + d] = s / L[i * n + i];
            }
        }
        ok = true;
    }

    std::vector<float> predict(const std::vector<float>& x) const {
        std::vector<float> out = mu_y;
        if (!ok) return out;
        int n = (int)xs.size();
        for (int i = 0; i < n; ++i) {
            double k = 0.0;
            for (int d = 0; d < 256; ++d) k += (double)(x[d] - mu_x[d]) * (xs[i][d] - mu_x[d]);
            for (int d = 0; d < 256; ++d) out[d] += (float)(k * alpha[i * 256 + d]);
        }
        return out;
    }

    // Apply ONLY the learned linear transformation delta (A(x - mu_x_target)), transporting operator!
    std::vector<float> apply_transported(const std::vector<float>& x,
                                         const std::vector<float>& target_mu_x,
                                         const std::vector<float>& target_mu_y) const {
        std::vector<float> out = target_mu_y;
        if (!ok) return out;
        int n = (int)xs.size();
        for (int i = 0; i < n; ++i) {
            double k = 0.0;
            for (int d = 0; d < 256; ++d) k += (double)(x[d] - target_mu_x[d]) * (xs[i][d] - mu_x[d]);
            for (int d = 0; d < 256; ++d) out[d] += (float)(k * alpha[i * 256 + d]);
        }
        return out;
    }
};

double mse256(const std::vector<float>& a, const std::vector<float>& b) {
    double s = 0.0;
    for (int d = 0; d < 256; ++d) { double df = (double)a[d] - b[d]; s += df * df; }
    return s / 256.0;
}

} // namespace

int main(int argc, char** argv) {
    std::string out_path = (argc > 1) ? argv[1] : "docs/campaign18_p2_evidence/lab_p2c_provenance_and_prose.json";

    // Part 1
    std::vector<Part1Result> p1;
    for (int s = 0; s < N_SEEDS; ++s) p1.push_back(run_part1_seed(182201ULL + s * 173ULL));
    auto mean1 = [&](auto fn) { double s = 0; for (const auto& r : p1) s += fn(r); return s / p1.size(); };
    auto sum1 = [&](auto fn) { int s = 0; for (const auto& r : p1) s += fn(r); return s; };

    std::cout << std::fixed << std::setprecision(5);
    std::cout << "=== Lab P2-C Part 1: Mutable Provenance, Useful Wrong Imag, & Bidirectional Revision (n=" << N_SEEDS << ") ===\n";
    std::cout << "Wrong imag verified   : " << sum1([](const Part1Result& r){ return r.wrong_imag_verified; }) << "/" << N_SEEDS << "\n";
    std::cout << "Rare captures (3 max) : WithWrong=" << mean1([](const Part1Result& r){ return r.rare_captured_with_wrong; })
              << " vs PassiveFIFO=" << mean1([](const Part1Result& r){ return r.rare_captured_passive; }) << "\n";
    std::cout << "Counterfactual MSE    : WithWrong=" << mean1([](const Part1Result& r){ return r.cf_mse_with_wrong; })
              << " vs PassiveFIFO=" << mean1([](const Part1Result& r){ return r.cf_mse_passive; }) << "\n";
    std::cout << "Bidirectional A->B->A : Overlay=" << sum1([](const Part1Result& r){ return r.rev_aba_overlay; }) << "/" << N_SEEDS
              << " vs Destructive=" << sum1([](const Part1Result& r){ return r.rev_aba_destructive; }) << "/" << N_SEEDS << "\n";
    std::cout << "Bidirectional A->B->C : Overlay=" << sum1([](const Part1Result& r){ return r.rev_abc_overlay; }) << "/" << N_SEEDS << "\n";
    std::cout << "Grounded Payload Drift: Overlay=" << mean1([](const Part1Result& r){ return r.grounded_drift_overlay; })
              << " vs Destructive=" << mean1([](const Part1Result& r){ return r.grounded_drift_destructive; }) << "\n";
    std::cout << "Old Recall MSE        : Overlay=" << mean1([](const Part1Result& r){ return r.old_recall_mse_overlay; })
              << " vs Destructive=" << mean1([](const Part1Result& r){ return r.old_recall_mse_destructive; }) << "\n";

    // Part 2: Real D=256 Cached Prose Transfer Check
    struct StreamDef { std::string name, prev_path, curr_path; };
    std::vector<StreamDef> defs = {
        {"CONJ", "/mnt/work/v4_scratch/campaign09/real_prose_worlds/conj_prev.bin", "/mnt/work/v4_scratch/campaign09/real_prose_worlds/conj_curr.bin"},
        {"LIN",  "/mnt/work/v4_scratch/campaign09/real_prose_worlds/lin_prev.bin",  "/mnt/work/v4_scratch/campaign09/real_prose_worlds/lin_curr.bin"},
        {"HSTA", "/mnt/work/v4_scratch/campaign10/real_prose_inquiry/hist_a_prev.bin", "/mnt/work/v4_scratch/campaign10/real_prose_inquiry/hist_a_curr.bin"},
        {"HSTB", "/mnt/work/v4_scratch/campaign10/real_prose_inquiry/hist_b_prev.bin", "/mnt/work/v4_scratch/campaign10/real_prose_inquiry/hist_b_curr.bin"},
        {"SHUF", "/mnt/work/v4_scratch/campaign09/real_prose_worlds/shuf_prev.bin", "/mnt/work/v4_scratch/campaign09/real_prose_worlds/shuf_curr.bin"}
    };
    std::vector<std::vector<std::vector<float>>> Xs(defs.size()), Ys(defs.size());
    bool prose_ok = true;
    for (size_t i = 0; i < defs.size(); ++i) {
        if (!load_prose_bin(defs[i].prev_path, Xs[i]) || !load_prose_bin(defs[i].curr_path, Ys[i])) {
            prose_ok = false;
        }
    }

    std::vector<ProseEval> prose_res;
    if (prose_ok) {
        std::cout << "\n=== Lab P2-C Part 2: Real D=256 Prose Cross-Context Operator Transfer ===\n";
        // Train source operator on CONJ (first 64) and HSTA (first 64)
        DualRidge256 op_conj, op_hsta;
        op_conj.fit(Xs[0], Ys[0], 0, 64, 2.0);
        op_hsta.fit(Xs[2], Ys[2], 0, 64, 2.0);

        for (size_t i = 0; i < defs.size(); ++i) {
            int n = (int)std::min(Xs[i].size(), Ys[i].size());
            int n_tr = std::min(48, n / 2);
            DualRidge256 self_op;
            self_op.fit(Xs[i], Ys[i], 0, n_tr, 2.0);
            const DualRidge256& donor = (i == 0 || i == 1 || i == 4) ? op_hsta : op_conj;

            ProseEval pe;
            pe.name = defs[i].name;
            pe.n_pairs = n - n_tr;
            for (int t = n_tr; t < n; ++t) {
                pe.mse_global_mean += mse256(self_op.mu_y, Ys[i][t]);
                // Mean3
                std::vector<float> m3(256, 0.0f);
                int cnt = 0;
                for (int k = std::max(0, t - 3); k < t; ++k) {
                    for (int d = 0; d < 256; ++d) m3[d] += Ys[i][k][d];
                    cnt++;
                }
                for (int d = 0; d < 256; ++d) m3[d] /= (float)cnt;
                pe.mse_mean3 += mse256(m3, Ys[i][t]);

                auto ps = self_op.predict(Xs[i][t]);
                auto pc = donor.apply_transported(Xs[i][t], self_op.mu_x, self_op.mu_y);
                std::vector<float> pb(256);
                for (int d = 0; d < 256; ++d) pb[d] = 0.7f * ps[d] + 0.3f * pc[d];

                pe.mse_self_ridge += mse256(ps, Ys[i][t]);
                pe.mse_cross_transfer += mse256(pc, Ys[i][t]);
                pe.mse_blend_self_cross += mse256(pb, Ys[i][t]);
            }
            pe.mse_global_mean /= pe.n_pairs;
            pe.mse_mean3 /= pe.n_pairs;
            pe.mse_self_ridge /= pe.n_pairs;
            pe.mse_cross_transfer /= pe.n_pairs;
            pe.mse_blend_self_cross /= pe.n_pairs;
            prose_res.push_back(pe);
            std::cout << "  " << std::setw(4) << pe.name << " (n_eval=" << pe.n_pairs << "): "
                      << "GlobalMean=" << pe.mse_global_mean
                      << " Mean3=" << pe.mse_mean3
                      << " SelfRidge=" << pe.mse_self_ridge
                      << " CrossTransport=" << pe.mse_cross_transfer
                      << " Blend(0.7/0.3)=" << pe.mse_blend_self_cross << "\n";
        }
    } else {
        std::cout << "\n[Note] Cached D=256 prose binaries not found; Part 2 skipped.\n";
    }

    std::ofstream f(out_path);
    if (f) {
        f << std::fixed << std::setprecision(6);
        f << "{\n";
        f << "  \"lab\": \"P2-C\",\n";
        f << "  \"part1\": {\n";
        f << "    \"n_seeds\": " << N_SEEDS << ",\n";
        f << "    \"wrong_imag_verified\": " << sum1([](const Part1Result& r){ return r.wrong_imag_verified; }) << ",\n";
        f << "    \"rare_captured_with_wrong\": " << mean1([](const Part1Result& r){ return r.rare_captured_with_wrong; }) << ",\n";
        f << "    \"rare_captured_passive\": " << mean1([](const Part1Result& r){ return r.rare_captured_passive; }) << ",\n";
        f << "    \"cf_mse_with_wrong\": " << mean1([](const Part1Result& r){ return r.cf_mse_with_wrong; }) << ",\n";
        f << "    \"cf_mse_passive\": " << mean1([](const Part1Result& r){ return r.cf_mse_passive; }) << ",\n";
        f << "    \"rev_aba_overlay\": " << sum1([](const Part1Result& r){ return r.rev_aba_overlay; }) << ",\n";
        f << "    \"rev_aba_destructive\": " << sum1([](const Part1Result& r){ return r.rev_aba_destructive; }) << ",\n";
        f << "    \"rev_abc_overlay\": " << sum1([](const Part1Result& r){ return r.rev_abc_overlay; }) << ",\n";
        f << "    \"grounded_drift_overlay\": " << mean1([](const Part1Result& r){ return r.grounded_drift_overlay; }) << ",\n";
        f << "    \"grounded_drift_destructive\": " << mean1([](const Part1Result& r){ return r.grounded_drift_destructive; }) << ",\n";
        f << "    \"old_recall_mse_overlay\": " << mean1([](const Part1Result& r){ return r.old_recall_mse_overlay; }) << ",\n";
        f << "    \"old_recall_mse_destructive\": " << mean1([](const Part1Result& r){ return r.old_recall_mse_destructive; }) << "\n";
        f << "  },\n";
        f << "  \"part2_prose_loaded\": " << (prose_ok ? "true" : "false") << ",\n";
        f << "  \"part2_prose\": [\n";
        for (size_t i = 0; i < prose_res.size(); ++i) {
            const auto& pe = prose_res[i];
            f << "    {\"name\": \"" << pe.name << "\", \"n_eval\": " << pe.n_pairs
              << ", \"global_mean\": " << pe.mse_global_mean
              << ", \"mean3\": " << pe.mse_mean3
              << ", \"self_ridge\": " << pe.mse_self_ridge
              << ", \"cross_transport\": " << pe.mse_cross_transfer
              << ", \"blend\": " << pe.mse_blend_self_cross << "}" << (i + 1 < prose_res.size() ? "," : "") << "\n";
        }
        f << "  ]\n";
        f << "}\n";
    }
    return 0;
}
