// Campaign 18 Phase II — Wave 8C: Single-Individual Scaling & Throughput Self-Challenge
// Directly addresses PI Review critique: do NOT conflate B=256 independent instances or empty scans
// with single-individual scaling! Measures ONE living Continuum-G v4 individual across complexity tiers:
//   Tier 1: 4 ops, 32 imag slots, 64 recipes, 32 rdv centers
//   Tier 2: 16 ops, 64 imag slots, 128 recipes, 64 rdv centers
//   Tier 3: 32 ops, 128 imag slots, 256 recipes, 128 rdv centers
// Reports: RAM bytes, us/reaction, accepted useful constructions/sec, external observe() latency
// while actively imagining, and dormant quiet-state cost (us/check when Lambda == 0).

#include "../core/continuum_g_v4.hpp"
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>

namespace {

using namespace continuum_g;
using namespace continuum_g_v3;
using namespace continuum_g_v4;
constexpr int D = 24;

struct TierResult {
    int n_ops = 0;
    int max_imag = 0;
    int max_recipes = 0;
    int max_rdv = 0;
    size_t ram_bytes = 0;
    double us_per_reaction = 0.0;
    double useful_constructions_per_sec = 0.0;
    double us_per_observe_while_active = 0.0;
    double us_per_dormant_check = 0.0;
};

TierResult bench_tier(int n_ops, int max_imag, int max_recipes, int max_rdv) {
    TierResult r;
    r.n_ops = n_ops; r.max_imag = max_imag; r.max_recipes = max_recipes; r.max_rdv = max_rdv;

    ConfigV4 cfg;
    cfg.dim = D; cfg.max_imag_slots = max_imag; cfg.max_recipes = max_recipes; cfg.max_depth = 3;
    ContinuumGV4 v4(cfg, 189601ULL + n_ops * 17ULL);
    v4.rdv.max_centers = max_rdv;

    std::mt19937_64 rng(777 + n_ops);
    std::normal_distribution<double> nd(0.0, 0.5);

    // Populate n_ops valid synthetic operators with rank-6 subspaces
    for (int j = 0; j < n_ops; ++j) {
        ChainOperator cop;
        cop.id = j; cop.valid = true; cop.gen_level = 0; cop.mod_weight = 1.0;
        SubspaceOperator lay;
        lay.dim = D; lay.rank = 6; lay.valid = true;
        lay.mu_x.resize(D); lay.mu_d.resize(D);
        for (int d = 0; d < D; ++d) { lay.mu_x[d] = nd(rng) * 0.3; lay.mu_d[d] = nd(rng) * 0.3; }
        lay.U.assign(6, Vec(D, 0.0));
        for (int k = 0; k < 6; ++k) lay.U[k][(j * 3 + k) % D] = 1.0;
        lay.W.assign(D * 6, 0.0);
        for (int d = 0; d < D; ++d) for (int k = 0; k < 6; ++k) lay.W[d * 6 + k] = nd(rng) * 0.25;
        cop.layers.push_back(std::move(lay));
        v4.ops.push_back(std::move(cop));
    }

    // Add 8 grounded seeds
    for (int s = 0; s < 8; ++s) {
        Vec x(D); for (int d = 0; d < D; ++d) x[d] = nd(rng);
        v4.add_grounded(x, false, Vec(), 0.95);
    }

    // 1. Measure active reaction throughput & accepted useful constructions/sec
    int before_pool_ids = v4.next_cfg_id;
    int fired = 0;
    auto t0 = std::chrono::steady_clock::now();
    for (int step = 0; step < 400; ++step) {
        // Re-energize a grounded seed periodically ONLY for throughput measurement of active reactions
        if (v4.total_propensity() < 1e-12) {
            int g = step % 8;
            v4.pool[g].tension = 0.95;
            for (size_t j = 0; j < v4.ops.size(); ++j) v4.refractory[g][j] = 0.0;
        }
        if (v4.step_reaction()) fired++;
    }
    double active_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    int accepted = v4.next_cfg_id - before_pool_ids;
    r.us_per_reaction = (fired > 0) ? (active_s * 1e6 / fired) : 0.0;
    r.useful_constructions_per_sec = (active_s > 0) ? (accepted / active_s) : 0.0;

    // 2. Measure external observe(x, y) latency while pool/rdv/ops are populated
    auto t1 = std::chrono::steady_clock::now();
    for (int e = 0; e < 200; ++e) {
        Vec x(D), y(D);
        for (int d = 0; d < D; ++d) { x[d] = nd(rng); y[d] = v4.ops[e % n_ops].apply(x)[d]; }
        v4.observe(x, y);
    }
    double obs_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
    r.us_per_observe_while_active = obs_s * 1e6 / 200.0;

    // 3. Measure dormant quiet-state check cost (Lambda == 0)
    for (auto& n : v4.pool) n.tension = 0.0;
    auto t2 = std::chrono::steady_clock::now();
    double sink = 0.0;
    for (int q = 0; q < 1000; ++q) sink += v4.total_propensity();
    double dorm_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t2).count();
    if (sink < -1.0) std::cerr << sink;
    r.us_per_dormant_check = dorm_s * 1e6 / 1000.0;
    r.ram_bytes = v4.estimated_ram_bytes();
    return r;
}

} // namespace

int main(int argc, char** argv) {
    std::string out_path = (argc > 1) ? argv[1] : "docs/campaign18_p2_evidence/cg_v4_scaling_bench.json";
    std::vector<TierResult> res;
    res.push_back(bench_tier(4, 32, 64, 32));
    res.push_back(bench_tier(16, 64, 128, 64));
    res.push_back(bench_tier(32, 128, 256, 128));

    std::cout << std::fixed << std::setprecision(2);
    std::cout << "=== Wave 8C: Single-Individual Continuum-G v4 Scaling Benchmark ===\n";
    for (const auto& r : res) {
        std::cout << "  ops=" << r.n_ops << " imag=" << r.max_imag << " rec=" << r.max_recipes << " rdv=" << r.max_rdv
                  << " | RAM=" << (r.ram_bytes / 1024.0) << " KB"
                  << " | react=" << r.us_per_reaction << " us"
                  << " | useful=" << r.useful_constructions_per_sec << "/s"
                  << " | obs=" << r.us_per_observe_while_active << " us"
                  << " | dormant=" << r.us_per_dormant_check << " us\n";
    }

    std::ofstream f(out_path);
    if (f) {
        f << std::fixed << std::setprecision(3) << "{\n  \"study\": \"cg_v4_single_individual_scaling\",\n  \"tiers\": [\n";
        for (size_t i = 0; i < res.size(); ++i) {
            const auto& r = res[i];
            f << "    {\"n_ops\": " << r.n_ops << ", \"max_imag\": " << r.max_imag
              << ", \"max_recipes\": " << r.max_recipes << ", \"max_rdv\": " << r.max_rdv
              << ", \"ram_bytes\": " << r.ram_bytes
              << ", \"us_per_reaction\": " << r.us_per_reaction
              << ", \"useful_constructions_per_sec\": " << r.useful_constructions_per_sec
              << ", \"us_per_observe_while_active\": " << r.us_per_observe_while_active
              << ", \"us_per_dormant_check\": " << r.us_per_dormant_check << "}"
              << (i + 1 < res.size() ? "," : "") << "\n";
        }
        f << "  ]\n}\n";
    }
    return 0;
}
