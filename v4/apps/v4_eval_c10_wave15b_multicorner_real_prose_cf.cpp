#include "v4/runtime/significance_field.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <set>
#include <string>
#include <vector>

using namespace v4;

namespace {

struct HarborRec {
    uint32_t w, t, idx;
    float prev[V4_DIM];
    float curr[V4_DIM];
};

bool load_harbor(const char* path, std::vector<HarborRec>& out) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;
    uint32_t n = 0, dim = 0;
    ifs.read(reinterpret_cast<char*>(&n), 4);
    ifs.read(reinterpret_cast<char*>(&dim), 4);
    if (!ifs || dim != V4_DIM) return false;
    out.resize(n);
    for (uint32_t i = 0; i < n; ++i) {
        ifs.read(reinterpret_cast<char*>(&out[i].w), 4);
        ifs.read(reinterpret_cast<char*>(&out[i].t), 4);
        ifs.read(reinterpret_cast<char*>(&out[i].idx), 4);
        ifs.read(reinterpret_cast<char*>(out[i].prev), V4_DIM * sizeof(float));
        ifs.read(reinterpret_cast<char*>(out[i].curr), V4_DIM * sizeof(float));
    }
    return static_cast<bool>(ifs);
}

static bool is_single_factor(uint32_t w, uint32_t t) { return (w != 1u && t == 1u) || (w == 1u && t != 1u); }
static bool is_corner(uint32_t w, uint32_t t) { return (w != 1u && t != 1u); }

static double eval_all_corners_err(const SignificanceField& sf, const std::vector<HarborRec>& recs, double& out_sh_err) {
    double err_all = 0.0, err_sh = 0.0;
    int cnt_all = 0, cnt_sh = 0;
    for (const auto& r : recs) {
        if (r.idx >= 12u && is_corner(r.w, r.t)) { // strictly held-out 4 paraphrases per corner!
            float pred[V4_DIM]{}, str = 0.0f, cb = 0.0f;
            double e = 1.0;
            if (sf.query_interpretation(r.prev, 1u, 1u, pred, str, cb, nullptr, false)) {
                e = 1.0 - static_cast<double>(sf.centered_cosine(pred, r.curr, 1u, 1u));
            }
            err_all += e; ++cnt_all;
            if (r.w == 2u && r.t == 2u) { err_sh += e; ++cnt_sh; }
        }
    }
    out_sh_err = cnt_sh > 0 ? (err_sh / cnt_sh) : 1.0;
    return cnt_all > 0 ? (err_all / cnt_all) : 1.0;
}

} // namespace

int main() {
    std::vector<HarborRec> recs;
    if (!load_harbor("/mnt/work/v4_scratch/c10_wave13_prose/wave13c_harbor_256.bin", recs)) {
        std::fprintf(stderr, "Failed to load wave13c_harbor_256.bin\n");
        return 1;
    }

    float cell_mu[9][V4_DIM]{};
    int cell_cnt[9]{};
    for (const auto& r : recs) {
        if (r.idx < 12u) {
            const uint32_t cid = r.w * 3u + r.t;
            for (uint32_t d = 0; d < V4_DIM; ++d) cell_mu[cid][d] += r.prev[d];
            cell_cnt[cid] += 1;
        }
    }
    for (int cid = 0; cid < 9; ++cid) {
        double n2 = 0.0;
        for (uint32_t d = 0; d < V4_DIM; ++d) {
            cell_mu[cid][d] /= std::max(1, cell_cnt[cid]);
            n2 += static_cast<double>(cell_mu[cid][d]) * cell_mu[cid][d];
        }
        const float inv = 1.0f / static_cast<float>(std::sqrt(n2) + 1e-12);
        for (uint32_t d = 0; d < V4_DIM; ++d) cell_mu[cid][d] *= inv;
    }

    constexpr int N_SEEDS = 8;
    constexpr int MAX_CYCLES = 6;

    double cf_asks_sum = 0.0, cf_uniq_corners = 0.0, cf_sh_found = 0.0;
    double cf_err_pre = 0.0, cf_err_post = 0.0, cf_sh_pre = 0.0, cf_sh_post = 0.0;
    double rnd_uniq_corners = 0.0, rnd_sh_found = 0.0, rnd_err_post = 0.0, rnd_sh_post = 0.0;
    double ctrl_fp_rate = 0.0;

    for (int seed = 0; seed < N_SEEDS; ++seed) {
        SignificanceConfig cfg{};
        cfg.mode = SigLawMode::META_AUTO;
        cfg.c08_self_dev = true;
        cfg.c09_func_geom = true;
        cfg.enable_tension_dynamics = true;
        cfg.enable_native_conflict = false;
        cfg.inquiry_threshold = 0.18f;
        cfg.sham_seed = 15200u + static_cast<uint32_t>(seed) * 97u;

        // 1) ALL_CORNERS_EXPLORED_CTRL false-positive check
        {
            SignificanceField sf_ctrl(cfg);
            std::vector<const HarborRec*> pool;
            for (const auto& r : recs)
                if (r.idx < 12u && (is_single_factor(r.w, r.t) || is_corner(r.w, r.t))) pool.push_back(&r);
            uint64_t rng = 0x123456789ABCDEFULL ^ (seed + 1) * 0xBF58476D1CE4E5B9ULL;
            auto next_u64 = [&]() { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; };
            uint64_t t_ms = 100ULL, seq = 1ULL;
            for (int p = 0; p < 2; ++p) {
                for (size_t i = pool.size(); i > 1; --i) std::swap(pool[i - 1], pool[next_u64() % i]);
                for (const HarborRec* r : pool) {
                    sf_ctrl.observe_transition(r->prev, r->curr, 1u, 1u, 1u, 1u, false, 0.0f, t_ms, seq++);
                    t_ms += 250ULL;
                }
            }
            for (int s = 0; s < 240; ++s) { t_ms += 100ULL; (void)sf_ctrl.maybe_retrograde_sweep(t_ms, seq); }
            if (sf_ctrl.stats().c10_cf_hole_active) ctrl_fp_rate += 1.0;
        }

        // 2) SINGLE_FACTOR_UNVISITED -> Multi-cycle Quadrant-Density I96 Exploration vs Yoked Random
        SignificanceField sf(cfg);
        std::vector<const HarborRec*> pool;
        for (const auto& r : recs)
            if (r.idx < 12u && is_single_factor(r.w, r.t)) pool.push_back(&r);
        uint64_t rng = 0x9E3779B97F4A7C15ULL ^ (seed + 1) * 0xBF58476D1CE4E5B9ULL;
        auto next_u64 = [&]() { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; };
        uint64_t t_ms = 100ULL, seq = 1ULL;
        for (int p = 0; p < 4; ++p) {
            for (size_t i = pool.size(); i > 1; --i) std::swap(pool[i - 1], pool[next_u64() % i]);
            for (const HarborRec* r : pool) {
                sf.observe_transition(r->prev, r->curr, 1u, 1u, 1u, 1u, false, 0.0f, t_ms, seq++);
                t_ms += 250ULL;
            }
        }
        for (int s = 0; s < 240; ++s) { t_ms += 100ULL; (void)sf.maybe_retrograde_sweep(t_ms, seq); }

        double sh_pre = 0.0;
        cf_err_pre += eval_all_corners_err(sf, recs, sh_pre);
        cf_sh_pre += sh_pre;

        // Fork yoked random twin
        std::vector<uint8_t> snap;
        sf.serialize(snap);
        SignificanceField sf_rnd(cfg);
        sf_rnd.deserialize(snap.data(), snap.size());
        uint64_t t_r = t_ms, seq_r = seq;

        std::set<int> cf_corners, rnd_corners;
        int n_cf_asks = 0;
        for (int cyc = 0; cyc < MAX_CYCLES; ++cyc) {
            NativeInquiryProposal prop{};
            for (int q_try = 0; q_try < 5; ++q_try) {
                t_ms += 500ULL;
                auto p_try = sf.query_native_inquiry(t_ms, 1u, 1u, seq);
                if (p_try.wants_to_inquire && p_try.inquiry_origin == 2u) { prop = p_try; break; }
            }
            if (!prop.wants_to_inquire) break;
            ++n_cf_asks;

            // Match emitted query_z256 against all 9 unlabeled real-prose cells!
            int best_cid = 0;
            float best_cos = -1e9f;
            for (int cid = 0; cid < 9; ++cid) {
                float c = sf.centered_cosine(prop.query_z256, cell_mu[cid], 1u, 1u);
                if (c > best_cos) { best_cos = c; best_cid = cid; }
            }
            uint32_t bw = static_cast<uint32_t>(best_cid / 3), bt = static_cast<uint32_t>(best_cid % 3);
            if (is_corner(bw, bt)) cf_corners.insert(best_cid);
            // World answers with 12 real prose examples from queried cell (train split only!)
            for (const auto& r : recs) {
                if (r.idx < 12u && r.w == bw && r.t == bt) {
                    sf.observe_transition(r.prev, r.curr, 1u, 1u, 1u, 1u, false, 0.0f, t_ms, seq++);
                    t_ms += 250ULL;
                }
            }
            for (int s = 0; s < 160; ++s) { t_ms += 100ULL; (void)sf.maybe_retrograde_sweep(t_ms, seq); }

            // Matched-budget yoked random twin queries a random cell among 9
            int rcid = static_cast<int>(next_u64() % 9ULL);
            uint32_t rw = static_cast<uint32_t>(rcid / 3), rt = static_cast<uint32_t>(rcid % 3);
            if (is_corner(rw, rt)) rnd_corners.insert(rcid);
            for (const auto& r : recs) {
                if (r.idx < 12u && r.w == rw && r.t == rt) {
                    sf_rnd.observe_transition(r.prev, r.curr, 1u, 1u, 1u, 1u, false, 0.0f, t_r, seq_r++);
                    t_r += 250ULL;
                }
            }
            for (int s = 0; s < 160; ++s) { t_r += 100ULL; (void)sf_rnd.maybe_retrograde_sweep(t_r, seq_r); }
        }

        double sh_cf = 0.0, sh_rnd = 0.0;
        cf_err_post += eval_all_corners_err(sf, recs, sh_cf);
        cf_sh_post += sh_cf;
        rnd_err_post += eval_all_corners_err(sf_rnd, recs, sh_rnd);
        rnd_sh_post += sh_rnd;
        cf_asks_sum += n_cf_asks;
        cf_uniq_corners += cf_corners.size();
        rnd_uniq_corners += rnd_corners.size();
        if (cf_corners.count(8)) cf_sh_found += 1.0; // cid=8 is storm+high!
        if (rnd_corners.count(8)) rnd_sh_found += 1.0;
    }

    const double inv = 1.0 / N_SEEDS;
    cf_asks_sum *= inv; cf_uniq_corners *= inv; cf_sh_found *= inv;
    cf_err_pre *= inv; cf_err_post *= inv; cf_sh_pre *= inv; cf_sh_post *= inv;
    rnd_uniq_corners *= inv; rnd_sh_found *= inv; rnd_err_post *= inv; rnd_sh_post *= inv;
    ctrl_fp_rate *= inv;

    std::printf("=== Campaign 10 Wave 15B: Multi-Cycle Quadrant-Density Live I96 on Real Qwen3 Harbor Prose (n=%d) ===\n", N_SEEDS);
    std::printf("ALL_CORNERS_EXPLORED_CTRL FP: %.1f%%\n", 100.0 * ctrl_fp_rate);
    std::printf("Arm                    | Asks | UniqCorners/4 | FoundStormHigh | AllCornersErr | StormHighErr\n");
    std::printf("%-22s | %4.2f | %13.2f | %13.1f%% | %13.4f | %12.4f\n",
                "BEFORE_INQUIRY", 0.0, 0.0, 0.0, cf_err_pre, cf_sh_pre);
    std::printf("%-22s | %4.2f | %13.2f | %13.1f%% | %13.4f | %12.4f\n",
                "LIVE_I96_QUADRANT_CF", cf_asks_sum, cf_uniq_corners, 100.0 * cf_sh_found, cf_err_post, cf_sh_post);
    std::printf("%-22s | %4.2f | %13.2f | %13.1f%% | %13.4f | %12.4f\n",
                "YOKED_RANDOM_MATCHED", cf_asks_sum, rnd_uniq_corners, 100.0 * rnd_sh_found, rnd_err_post, rnd_sh_post);

    std::ofstream ofs("docs/campaign10_evidence/wave15b_multicorner_real_prose_cf.json");
    ofs << "{\n  \"campaign\": \"C10_Wave15B_Live_I96_Quadrant_MultiCorner_RealProse\",\n"
        << "  \"n_seeds\": " << N_SEEDS << ", \"max_cycles\": " << MAX_CYCLES << ",\n"
        << "  \"ctrl_all_explored_fp\": " << ctrl_fp_rate << ",\n"
        << "  \"before_inquiry\": {\"all_corners_err\": " << cf_err_pre << ", \"storm_high_err\": " << cf_sh_pre << "},\n"
        << "  \"live_i96_quadrant\": {\"mean_asks\": " << cf_asks_sum << ", \"uniq_corners_found\": " << cf_uniq_corners
        << ", \"found_storm_high_rate\": " << cf_sh_found << ", \"all_corners_err\": " << cf_err_post
        << ", \"storm_high_err\": " << cf_sh_post << "},\n"
        << "  \"yoked_random\": {\"mean_asks\": " << cf_asks_sum << ", \"uniq_corners_found\": " << rnd_uniq_corners
        << ", \"found_storm_high_rate\": " << rnd_sh_found << ", \"all_corners_err\": " << rnd_err_post
        << ", \"storm_high_err\": " << rnd_sh_post << "}\n}\n";
    return 0;
}
