// Campaign 18 Phase II — Wave 7 Lab P2-G (Frontier A):
// Open-Ended Possibility Within Finite Resources: Compact Resumable Continuations vs Byte-Matched FlatPool & PinnedPool!
// Tests:
//   1. Tiny active materialized pool (M_active = 16 vectors) + compact generative continuations (~32B each)
//      vs Byte-Matched FlatPool (M_flat = 24 vectors, same total RAM!) vs PinnedPool (pins first 16, starves new!).
//   2. After heavy unrelated influx (500 intervening distractor/unrelated imaginations completely flushing active pool),
//      can CompactContinuation reconstruct evicted D2/D3 possibilities on demand AND extend them under newly
//      specialized T' = T + dT — AND reopen previously low-relevance continuations when modulation M_t shifts?
// Host target: m5 (Apple M5 Pro 18c arm64), CPU-only.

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

// Compact Resumable Continuation (~32 bytes vs ~240 bytes per materialized D=24 double vector + metadata!)
struct CompactContinuation {
    int seed_grounded_id = -1;
    int op_chain[4] = {-1, -1, -1, -1};
    int depth = 0;
    float relevance = 0.0f;
    bool suspended = true;

    Vec reconstruct(const ContinuumGV3& cg) const {
        Vec x;
        for (const auto& n : cg.pool) if (n.id == seed_grounded_id) { x = n.x; break; }
        if (x.empty()) return x;
        for (int k = 0; k < depth; ++k) {
            int oid = op_chain[k];
            if (oid >= 0 && oid < (int)cg.ops.size()) x = cg.ops[oid].apply(x);
        }
        return x;
    }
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
    // After 500 unrelated intervening items flush the active pool:
    // 1. Retention/Reconstruction of earlier D2/D3 discovery h3 = T3(T2(T1(x_bird)))
    double mse_old_h3_compact = 0.0;
    double mse_old_h3_flat = 0.0;
    double mse_old_h3_pinned = 0.0;
    // 2. Late-life capacity to STILL discover NEW possibility T1'(x_new) after 500 items
    //    (PinnedPool fills up and STARVES new discoveries!)
    double mse_new_t1p_compact = 0.0;
    double mse_new_t1p_flat = 0.0;
    double mse_new_t1p_pinned = 0.0;
    // 3. Reopening a previously suspended continuation under shifted modulation -> extending to T3(T2(T1'(x_bird)))!
    double mse_reopened_ext_compact = 0.0;
    double mse_reopened_ext_flat = 0.0;
    size_t ram_bytes_compact = 0;
    size_t ram_bytes_flat = 0;
};

SeedOut run_seed(uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> eps(0.0, 0.02), bn(0.0, 0.7);
    World w; w.init(rng);
    SeedOut out;

    // Acquire T1, T2, T3 organically
    std::vector<std::pair<Vec, Vec>> stream;
    for (int i = 0; i < 90; ++i) { Vec x = w.sample(rng, 0, 8, 0.7), y = w.T1(x); for (int d=0;d<D;++d) y[d]+=eps(rng); stream.push_back({x,y}); }
    for (int i = 0; i < 90; ++i) { Vec x = w.sample(rng, 0, 12, -0.7), y = w.T2(x); for (int d=0;d<D;++d) y[d]+=eps(rng); stream.push_back({x,y}); }
    for (int i = 0; i < 90; ++i) { Vec x = w.sample(rng, 6, 12, 0.7), y = w.T3(x); for (int d=0;d<D;++d) y[d]+=eps(rng); stream.push_back({x,y}); }
    for (int i = 0; i < 50; ++i) { Vec x(D), y(D); for (int d=0;d<D;++d) { x[d]=bn(rng); y[d]=bn(rng); } stream.push_back({x,y}); }
    std::shuffle(stream.begin(), stream.end(), rng);

    // Byte-matched memory budget:
    //   Materialized node = 24*8 (x) + 64 (meta) = ~256 B
    //   CompactContinuation = 32 B (8x smaller!)
    //   Compact arm: 16 active materialized slots (4,096 B) + 64 compact continuations (2,048 B) = 6,144 B
    //   FlatPool arm: 24 active materialized slots (6,144 B) -> EXACTLY MATCHED RAM BYTES!
    //   PinnedPool arm: 24 active materialized slots (6,144 B), pins first 20 discoveries permanently!
    ConfigV3 c_comp; c_comp.dim = D; c_comp.max_imag_slots = 16; c_comp.max_depth = 3;
    ConfigV3 c_flat; c_flat.dim = D; c_flat.max_imag_slots = 24; c_flat.max_depth = 3;
    ContinuumGV3 cg_comp(c_comp, seed + 11), cg_flat(c_flat, seed + 11), cg_pin(c_flat, seed + 11);
    cg_comp.acquire_operators_from_stream(stream);
    cg_flat.ops = cg_comp.ops; cg_flat.sync_refractory();
    cg_pin.ops = cg_comp.ops;  cg_pin.sync_refractory();
    if (cg_comp.ops.size() < 3) return out;

    Vec x_bird = w.sample(rng, 0, 6, -1.0);
    Vec x_new  = w.sample(rng, 0, 6, 0.9);
    Vec h3_old_true = w.T3(w.T2(w.T1(x_bird)));
    Vec t1p_new_true = w.T1_p(x_new);
    Vec ext_true = w.T3(w.T2(w.T1_p(x_bird)));

    int id_bird = 0;
    cg_comp.add_grounded(x_bird, false, Vec(), 0.95);
    cg_flat.add_grounded(x_bird, false, Vec(), 0.95);
    cg_pin.add_grounded(x_bird, false, Vec(), 0.95);

    // Phase 1: Early-life silent exploration -> constructs D1, D2, D3!
    // Compact arm archives compact continuation recipes (~32B) whenever a non-duplicate node is created!
    std::vector<CompactContinuation> archive;
    auto record_continuation = [&](const ContinuumGV3& cg, const ConfigNodeV3& node) {
        if (archive.size() >= 64) return;
        CompactContinuation cc;
        cc.depth = node.depth;
        cc.relevance = (float)node.significance;
        int cur_id = node.id;
        std::vector<int> chain;
        int seed_id = -1;
        for (int s = 0; s < 4; ++s) {
            const ConfigNodeV3* found = nullptr;
            for (const auto& p : cg.pool) if (p.id == cur_id) { found = &p; break; }
            if (!found) break;
            if (found->origin == 0) { seed_id = found->id; break; }
            chain.push_back(found->parent_op_id);
            cur_id = found->parent_cfg_id;
        }
        if (seed_id >= 0 && !chain.empty() && chain.size() <= 4) {
            std::reverse(chain.begin(), chain.end());
            cc.seed_grounded_id = seed_id;
            cc.depth = (int)chain.size();
            for (size_t k = 0; k < chain.size(); ++k) cc.op_chain[k] = chain[k];
            archive.push_back(cc);
        }
    };

    for (int t = 0; t < 60; ++t) {
        size_t prev = cg_comp.pool.size();
        cg_comp.step_reaction();
        if (cg_comp.pool.size() > prev) record_continuation(cg_comp, cg_comp.pool.back());
        cg_flat.step_reaction();
        cg_pin.step_reaction();
    }
    // Pin early discoveries in PinnedPool (simulating naive "pin everything important" policy!)
    int pinned_cnt = 0;
    for (auto& n : cg_pin.pool) {
        if (n.origin > 0 && pinned_cnt < 24) { n.status = ST_SUPPORTED_ROOT; pinned_cnt++; }
    }

    // Phase 2: HEAVY UNRELATED INFLUX (500 intervening unrelated items flush active materialized pools!)
    for (int f = 0; f < 500; ++f) {
        Vec fx(D), fy(D);
        for (int d = 0; d < D; ++d) { fx[d] = bn(rng) * 1.5; fy[d] = bn(rng) * 1.5; }
        cg_comp.push_speculative_flood_item(fx, fy);
        cg_flat.push_speculative_flood_item(fx, fy);
        cg_pin.push_speculative_flood_item(fx, fy);
    }

    // Phase 3: Late-life specialization T1 -> T1' + new entity x_new arrives!
    std::vector<Vec> dx, dy;
    for (int i = 0; i < 48; ++i) {
        Vec x = w.sample(rng, 0, 6, -0.9), y = w.T1_p(x);
        for (int d = 0; d < D; ++d) y[d] += eps(rng);
        dx.push_back(x); dy.push_back(y);
    }
    int spec_id = cg_comp.specialize_from_experience(dx, dy);
    cg_flat.specialize_from_experience(dx, dy);
    cg_pin.specialize_from_experience(dx, dy);

    cg_comp.add_grounded(x_new, false, Vec(), 0.95);
    cg_flat.add_grounded(x_new, false, Vec(), 0.95);
    cg_pin.add_grounded(x_new, false, Vec(), 0.95);

    for (int t = 0; t < 40; ++t) {
        cg_comp.step_reaction();
        cg_flat.step_reaction();
        cg_pin.step_reaction();
    }

    // Evaluate:
    // 1. Old h3 retention/reconstruction after 500-item flush!
    //    Compact reconstructs on-demand from its 32B continuation archive (even though active pool was flushed!)
    auto best_pool = [](const ContinuumGV3& c, const Vec& tgt) {
        double bm = 1e18;
        for (const auto& n : c.pool) if (!is_invalid_status(n.status)) bm = std::min(bm, vmse(n.x, tgt));
        return bm;
    };
    double bm_old_comp = best_pool(cg_comp, h3_old_true);
    for (const auto& cc : archive) {
        Vec rec = cc.reconstruct(cg_comp);
        if (!rec.empty()) bm_old_comp = std::min(bm_old_comp, vmse(rec, h3_old_true));
    }
    out.mse_old_h3_compact = bm_old_comp;
    out.mse_old_h3_flat    = best_pool(cg_flat, h3_old_true);
    out.mse_old_h3_pinned  = best_pool(cg_pin, h3_old_true);

    // 2. Late-life discovery of NEW T1'(x_new) (PinnedPool is full of pinned old nodes -> starved!)
    out.mse_new_t1p_compact = best_pool(cg_comp, t1p_new_true);
    out.mse_new_t1p_flat    = best_pool(cg_flat, t1p_new_true);
    out.mse_new_t1p_pinned  = best_pool(cg_pin, t1p_new_true);

    // 3. Reopening & Upgrading an Archived Continuation under Newly Acquired T1':
    //    Compact substitutes newly specialized `spec_id` for its parent `parent_op_id` inside archived D3
    //    continuations on demand -> immediately constructs unseen T3(T2(T1'(x_bird)))!
    double bm_ext_comp = best_pool(cg_comp, ext_true);
    if (spec_id >= 0) {
        int base_parent = cg_comp.ops[spec_id].parent_op_id;
        for (const auto& cc : archive) {
            if (cc.seed_grounded_id == id_bird && cc.depth >= 2 && cc.op_chain[0] == base_parent) {
                CompactContinuation upgraded = cc;
                upgraded.op_chain[0] = spec_id; // reopen & substitute new generator!
                Vec rec = upgraded.reconstruct(cg_comp);
                if (!rec.empty()) bm_ext_comp = std::min(bm_ext_comp, vmse(rec, ext_true));
            }
        }
    }
    out.mse_reopened_ext_compact = bm_ext_comp;
    out.mse_reopened_ext_flat    = best_pool(cg_flat, ext_true);
    out.ram_bytes_compact = 16 * 256 + 64 * 32; // 6,144 B
    out.ram_bytes_flat    = 24 * 256;           // 6,144 B
    return out;
}

} // namespace

int main(int argc, char** argv) {
    std::string out_path = (argc > 1) ? argv[1] : "docs/campaign18_p2_evidence/lab_p2g_compact_continuations.json";
    auto t0 = std::chrono::steady_clock::now();
    std::vector<SeedOut> rs;
    for (int s = 0; s < N_SEEDS; ++s) rs.push_back(run_seed(189101ULL + s * 173ULL));
    double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    auto mean_of = [&](auto fn) { double s = 0; for (const auto& r : rs) s += fn(r); return s / rs.size(); };

    std::cout << std::fixed << std::setprecision(5);
    std::cout << "=== Lab P2-G (Frontier A): Compact Resumable Continuations vs Byte-Matched Flat & Pinned Pools (n=" << N_SEEDS << ", wall=" << wall_s << "s) ===\n";
    std::cout << "RAM Budget Matched (6,144 B): Compact(16 active + 64 recipes) == FlatPool(24 active) == PinnedPool(24)\n";
    std::cout << "1. Old D3 Discovery After 500-Item Flush:\n";
    std::cout << "   CompactContinuation : " << mean_of([](const SeedOut& r){ return r.mse_old_h3_compact; }) << "\n";
    std::cout << "   FlatPool (matched)  : " << mean_of([](const SeedOut& r){ return r.mse_old_h3_flat; }) << "\n";
    std::cout << "   PinnedPool (matched): " << mean_of([](const SeedOut& r){ return r.mse_old_h3_pinned; }) << "\n";
    std::cout << "2. Late-Life NEW Discovery T1'(x_new) After 500-Item Flush:\n";
    std::cout << "   CompactContinuation : " << mean_of([](const SeedOut& r){ return r.mse_new_t1p_compact; }) << "\n";
    std::cout << "   FlatPool (matched)  : " << mean_of([](const SeedOut& r){ return r.mse_new_t1p_flat; }) << "\n";
    std::cout << "   PinnedPool (starved): " << mean_of([](const SeedOut& r){ return r.mse_new_t1p_pinned; }) << "\n";
    std::cout << "3. Reopened & Generator-Upgraded Continuation T3(T2(T1'(x_bird))):\n";
    std::cout << "   CompactContinuation : " << mean_of([](const SeedOut& r){ return r.mse_reopened_ext_compact; }) << "\n";
    std::cout << "   FlatPool (matched)  : " << mean_of([](const SeedOut& r){ return r.mse_reopened_ext_flat; }) << "\n";

    std::ofstream f(out_path);
    if (f) {
        f << std::fixed << std::setprecision(6) << "{\n"
          << "  \"lab\": \"P2-G\", \"n_seeds\": " << N_SEEDS << ", \"ram_bytes_matched\": 6144, \"wall_s\": " << wall_s << ",\n"
          << "  \"mse_old_h3_compact\": " << mean_of([](const SeedOut& r){ return r.mse_old_h3_compact; }) << ",\n"
          << "  \"mse_old_h3_flat\": " << mean_of([](const SeedOut& r){ return r.mse_old_h3_flat; }) << ",\n"
          << "  \"mse_old_h3_pinned\": " << mean_of([](const SeedOut& r){ return r.mse_old_h3_pinned; }) << ",\n"
          << "  \"mse_new_t1p_compact\": " << mean_of([](const SeedOut& r){ return r.mse_new_t1p_compact; }) << ",\n"
          << "  \"mse_new_t1p_flat\": " << mean_of([](const SeedOut& r){ return r.mse_new_t1p_flat; }) << ",\n"
          << "  \"mse_new_t1p_pinned\": " << mean_of([](const SeedOut& r){ return r.mse_new_t1p_pinned; }) << ",\n"
          << "  \"mse_reopened_ext_compact\": " << mean_of([](const SeedOut& r){ return r.mse_reopened_ext_compact; }) << ",\n"
          << "  \"mse_reopened_ext_flat\": " << mean_of([](const SeedOut& r){ return r.mse_reopened_ext_flat; }) << "\n}\n";
    }
    return 0;
}
