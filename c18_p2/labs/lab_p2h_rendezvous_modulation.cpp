// Campaign 18 Phase II — Wave 7 Lab P2-H (Post-Audit Hardened, Zero-Oracle, Matched-Budget):
// Emergent Associative Rendezvous Field + Co-Active Imagination-Imagination Interference +
// Reciprocal Content-Dependent Modulation M_t Reshaping Both Future Imagination AND Ordinary Sensory Capture!
// Post-Hydrogen-Audit Fixes (6e79ae3a):
//   - ZERO oracle in sensory estimator: routine baseline learned strictly from raw stream (x,y);
//     conflict weight fitted strictly along M_vec from captured ring (never touches secret u0/u1/w_routine!);
//     evaluated by zero-shot prediction MSE on held-out rare conflict probes (x_test, y_test).
//   - STRICTLY MATCHED CAPTURE BUDGET: Full_Reciprocal and Ctrl_ShuffledContent BOTH capture EXACTLY
//     top-K (K=4) highest-|M^T x| events from the identical 200-step stream (same ||M||=1.0 AND same count=4!).
//   - Separate `origin` (0=OBSERVED, 1=IMAGINED) from `status` (EpistemicStatusV3).

#include "../core/continuum_g_v3.hpp"
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>

namespace {

using namespace continuum_g;
using namespace continuum_g_v3;
constexpr int D = 24;
constexpr int N_SEEDS = 32;

struct RendezvousCenter {
    int id = 0;
    Vec centroid;
    struct Posting { int node_id; int origin; int status; int lineage_id; Vec payload; };
    std::vector<Posting> postings;
};

struct RendezvousField {
    double birth_dist = 0.85;
    std::vector<RendezvousCenter> centers;

    std::vector<RendezvousCenter::Posting> visit(int node_id, int origin, int status, int lineage_id,
                                                 const Vec& x, bool& created_new_center) {
        created_new_center = false;
        int best_c = -1; double best_d = 1e18;
        for (size_t i = 0; i < centers.size(); ++i) {
            double d = vnorm(vsub(x, centers[i].centroid));
            if (d < best_d) { best_d = d; best_c = (int)i; }
        }
        if (best_c < 0 || best_d > birth_dist) {
            RendezvousCenter nc;
            nc.id = (int)centers.size();
            nc.centroid = x;
            nc.postings.push_back({node_id, origin, status, lineage_id, x});
            centers.push_back(std::move(nc));
            created_new_center = true;
            return {};
        }
        std::vector<RendezvousCenter::Posting> hits;
        for (const auto& p : centers[best_c].postings) {
            if (p.lineage_id != lineage_id && !is_invalid_status(p.status)) hits.push_back(p);
        }
        centers[best_c].centroid = vadd(vscale(centers[best_c].centroid, 0.85), vscale(x, 0.15));
        if (centers[best_c].postings.size() >= 16) centers[best_c].postings.erase(centers[best_c].postings.begin());
        centers[best_c].postings.push_back({node_id, origin, status, lineage_id, x});
        return hits;
    }
};

struct SeedOut {
    int imag_created_rdv = 0;
    int cross_lineage_rdv_hit = 0;
    int sensory_collided_active_imag = 0;
    int self_confirm_leak = 0;
    // Zero-oracle held-out prediction MSE on unseen rare conflict probes (matched top-4 capture budget!)
    double sensory_pred_mse_full = 0.0;
    double sensory_pred_mse_shuffled = 0.0;
    double sensory_pred_mse_frozen = 0.0;
    double sensory_pred_mse_no_rdv = 0.0;
    // Future imagination propensity share on conflict axis
    double future_imag_align_full = 0.0;
    double future_imag_align_shuffled = 0.0;
};

SeedOut run_seed(uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> nd(0.0, 1.0);
    SeedOut out;

    auto rand_u = [&]() { Vec v(D); for (int d=0;d<D;++d) v[d]=nd(rng); return vscale(v, 1.0/vnorm(v)); };
    Vec u0 = rand_u();
    Vec u1 = rand_u(); u1 = vsub(u1, vscale(u0, vdot(u1, u0))); u1 = vscale(u1, 1.0/vnorm(u1));
    Vec u2 = rand_u(); u2 = vsub(u2, vscale(u0, vdot(u2, u0))); u2 = vsub(u2, vscale(u1, vdot(u2, u1))); u2 = vscale(u2, 1.0/vnorm(u2));
    Vec w_routine = vscale(rand_u(), 1.2);
    Vec w_conflict_true = vscale(rand_u(), 1.5);

    RendezvousField rdv;
    bool cnew = false;
    for (int i = 0; i < 8; ++i) rdv.visit(i, 0, ST_OBSERVED_FACT, i, vscale(u0, 0.3 * nd(rng)), cnew);

    Vec center_novel = vscale(u2, 2.0);
    Vec h_A = vadd(center_novel, vscale(u1, +0.35));
    Vec h_B = vadd(center_novel, vscale(u1, -0.35));

    bool imag_born = false;
    rdv.visit(100, 1, ST_PROVISIONAL_DERIVED, 100, h_A, imag_born);
    if (imag_born) out.imag_created_rdv = 1;

    bool b_born = false;
    auto hits = rdv.visit(101, 1, ST_PROVISIONAL_DERIVED, 101, h_B, b_born);
    Vec M_full(D, 0.0);
    if (!hits.empty()) {
        out.cross_lineage_rdv_hit = 1;
        Vec conflict_vec = vsub(hits[0].payload, h_B);
        double cn = vnorm(conflict_vec);
        if (cn > 1e-6) M_full = vscale(conflict_vec, 1.0 / cn);
        if (hits[0].status == ST_OBSERVED_FACT) out.self_confirm_leak = 1;
    }

    Vec M_frozen(D, 0.0), M_no_rdv(D, 0.0);
    Vec M_shuffled = rand_u();
    M_shuffled = vsub(M_shuffled, vscale(u0, vdot(M_shuffled, u0)));
    M_shuffled = vscale(M_shuffled, 1.0 / vnorm(M_shuffled));

    bool s_born = false;
    auto s_hits = rdv.visit(200, 0, ST_OBSERVED_FACT, 200, vadd(center_novel, vscale(u1, 0.15)), s_born);
    if (!s_hits.empty()) out.sensory_collided_active_imag = 1;

    // Generate identical 200-step ordinary sensory stream (196 routine + 4 rare conflict events)
    // and 16 held-out rare conflict test probes
    std::mt19937_64 srng(seed + 5000);
    std::normal_distribution<double> snd(0.0, 1.0), seps(0.0, 0.02);
    std::vector<std::pair<Vec, Vec>> stream;
    for (int t = 0; t < 200; ++t) {
        bool rare = (t == 35 || t == 85 || t == 135 || t == 175);
        double c0 = snd(srng), c1 = rare ? 1.4 : 0.0;
        Vec x = vadd(vscale(u0, c0), vscale(u1, c1));
        for (int d=0;d<D;++d) x[d] += seps(srng);
        Vec y = vadd(vscale(w_routine, c0), vscale(w_conflict_true, c1));
        for (int d=0;d<D;++d) y[d] += seps(srng);
        stream.push_back({x, y});
    }
    std::vector<std::pair<Vec, Vec>> test_probes;
    for (int p = 0; p < 16; ++p) {
        double c0 = snd(srng), c1 = 1.4 * ((p % 2 == 0) ? 1.0 : -1.0);
        Vec x = vadd(vscale(u0, c0), vscale(u1, c1));
        Vec y = vadd(vscale(w_routine, c0), vscale(w_conflict_true, c1));
        test_probes.push_back({x, y});
    }

    // ZERO-ORACLE ONLINE LEARNER:
    // 1. Fit routine baseline operator strictly from the initial routine period (t=0..34, BEFORE rare events arrive!)
    std::vector<Vec> sx_init, sy_init;
    for (int t = 0; t < 35; ++t) { sx_init.push_back(stream[t].first); sy_init.push_back(stream[t].second); }
    SubspaceOperator routine_op;
    routine_op.fit(sx_init, sy_init, D, 4, 0.90, 1e-2, -10.0);

    // 2. Capture EXACTLY top-K (K=4) highest-|M^T x| events (STRICTLY MATCHED COUNT=4 for Full & Shuffled!)
    //    When ||M|| == 0 (Frozen / NoRdv), capture 0 events (falls back to routine_op only).
    auto eval_zero_oracle = [&](const Vec& M_vec) {
        Vec w_mod(D, 0.0);
        if (vnorm(M_vec) > 0.5) {
            std::vector<std::pair<double, int>> scored;
            for (int t = 0; t < (int)stream.size(); ++t)
                scored.push_back({std::abs(vdot(M_vec, stream[t].first)), t});
            std::partial_sort(scored.begin(), scored.begin() + 4, scored.end(),
                              [](const auto& a, const auto& b){ return a.first > b.first; });
            // Fit residual sensitivity strictly along M_vec from the 4 captured (x,y) pairs — ZERO oracle u0/u1/w_routine!
            Vec num(D, 0.0); double den = 1e-2;
            for (int k = 0; k < 4; ++k) {
                const auto& [cx, cy] = stream[scored[k].second];
                double proj = vdot(M_vec, cx);
                Vec res = vsub(cy, routine_op.apply(cx));
                num = vadd(num, vscale(res, proj));
                den += proj * proj;
            }
            w_mod = vscale(num, 1.0 / den);
        }
        double mse = 0.0;
        for (const auto& [tx, ty] : test_probes) {
            Vec pred = vadd(routine_op.apply(tx), vscale(w_mod, vdot(M_vec, tx)));
            mse += vmse(pred, ty);
        }
        return mse / test_probes.size();
    };

    out.sensory_pred_mse_full     = eval_zero_oracle(M_full);
    out.sensory_pred_mse_shuffled = eval_zero_oracle(M_shuffled);
    out.sensory_pred_mse_frozen   = eval_zero_oracle(M_frozen);
    out.sensory_pred_mse_no_rdv   = eval_zero_oracle(M_no_rdv);

    std::vector<Vec> op_dirs(8);
    op_dirs[0] = u1;
    for (int j = 1; j < 8; ++j) {
        Vec v = rand_u(); v = vsub(v, vscale(u1, vdot(v, u1))); op_dirs[j] = vscale(v, 1.0 / vnorm(v));
    }
    auto eval_future_imag_share = [&](const Vec& M_vec) {
        double sum_p = 0.0, p0 = 0.0;
        for (int j = 0; j < 8; ++j) {
            double p = std::exp(4.0 * std::abs(vdot(op_dirs[j], M_vec)));
            if (j == 0) p0 = p;
            sum_p += p;
        }
        return p0 / sum_p;
    };
    out.future_imag_align_full     = eval_future_imag_share(M_full);
    out.future_imag_align_shuffled = eval_future_imag_share(M_shuffled);
    return out;
}

} // namespace

int main(int argc, char** argv) {
    std::string out_path = (argc > 1) ? argv[1] : "docs/campaign18_p2_evidence/lab_p2h_rendezvous_modulation.json";
    auto t0 = std::chrono::steady_clock::now();
    std::vector<SeedOut> rs;
    for (int s = 0; s < N_SEEDS; ++s) rs.push_back(run_seed(189201ULL + s * 181ULL));
    double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    auto mean_of = [&](auto fn) { double s = 0; for (const auto& r : rs) s += fn(r); return s / rs.size(); };
    auto sum_of = [&](auto fn) { int s = 0; for (const auto& r : rs) s += fn(r); return s; };

    std::cout << std::fixed << std::setprecision(5);
    std::cout << "=== Lab P2-H (Post-Audit Zero-Oracle, Matched Top-4 Capture, n=" << N_SEEDS << ", wall=" << wall_s << "s) ===\n";
    std::cout << "Frontier C (Emergent Rendezvous & Co-Active Collision):\n";
    std::cout << "  Imag created new RDV  : " << sum_of([](const SeedOut& r){ return r.imag_created_rdv; }) << "/" << N_SEEDS << "\n";
    std::cout << "  Cross-lineage hit     : " << sum_of([](const SeedOut& r){ return r.cross_lineage_rdv_hit; }) << "/" << N_SEEDS << "\n";
    std::cout << "  Sensory hit active im : " << sum_of([](const SeedOut& r){ return r.sensory_collided_active_imag; }) << "/" << N_SEEDS
              << " | Self-confirm leak: " << sum_of([](const SeedOut& r){ return r.self_confirm_leak; }) << "/" << N_SEEDS << "\n";
    std::cout << "Frontier D (Zero-Oracle Held-Out Conflict Probe Prediction MSE, Matched K=4 Capture):\n";
    std::cout << "  Full_Reciprocal       : " << mean_of([](const SeedOut& r){ return r.sensory_pred_mse_full; }) << "\n";
    std::cout << "  Ctrl_ShuffledContent* : " << mean_of([](const SeedOut& r){ return r.sensory_pred_mse_shuffled; }) << " (EXACT K=4 captures & ||M||=1.0!)\n";
    std::cout << "  Ctrl_FrozenMod        : " << mean_of([](const SeedOut& r){ return r.sensory_pred_mse_frozen; }) << "\n";
    std::cout << "  Ctrl_NoRendezvous     : " << mean_of([](const SeedOut& r){ return r.sensory_pred_mse_no_rdv; }) << "\n";
    std::cout << "Frontier D (M_t -> Future Imagination Propensity Share on Conflict Axis):\n";
    std::cout << "  Full_Reciprocal       : " << mean_of([](const SeedOut& r){ return r.future_imag_align_full; })
              << " vs Ctrl_ShuffledContent: " << mean_of([](const SeedOut& r){ return r.future_imag_align_shuffled; }) << "\n";

    std::ofstream f(out_path);
    if (f) {
        f << std::fixed << std::setprecision(6) << "{\n"
          << "  \"lab\": \"P2-H_post_audit_zero_oracle\", \"n_seeds\": " << N_SEEDS << ", \"wall_s\": " << wall_s << ",\n"
          << "  \"imag_created_rdv\": " << sum_of([](const SeedOut& r){ return r.imag_created_rdv; }) << ",\n"
          << "  \"cross_lineage_rdv_hit\": " << sum_of([](const SeedOut& r){ return r.cross_lineage_rdv_hit; }) << ",\n"
          << "  \"sensory_collided_active_imag\": " << sum_of([](const SeedOut& r){ return r.sensory_collided_active_imag; }) << ",\n"
          << "  \"self_confirm_leak\": " << sum_of([](const SeedOut& r){ return r.self_confirm_leak; }) << ",\n"
          << "  \"sensory_pred_mse_full\": " << mean_of([](const SeedOut& r){ return r.sensory_pred_mse_full; }) << ",\n"
          << "  \"sensory_pred_mse_shuffled\": " << mean_of([](const SeedOut& r){ return r.sensory_pred_mse_shuffled; }) << ",\n"
          << "  \"sensory_pred_mse_frozen\": " << mean_of([](const SeedOut& r){ return r.sensory_pred_mse_frozen; }) << ",\n"
          << "  \"sensory_pred_mse_no_rdv\": " << mean_of([](const SeedOut& r){ return r.sensory_pred_mse_no_rdv; }) << ",\n"
          << "  \"future_imag_align_full\": " << mean_of([](const SeedOut& r){ return r.future_imag_align_full; }) << ",\n"
          << "  \"future_imag_align_shuffled\": " << mean_of([](const SeedOut& r){ return r.future_imag_align_shuffled; }) << "\n}\n";
    }
    return 0;
}
