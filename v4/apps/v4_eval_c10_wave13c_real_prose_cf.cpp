#include "v4/runtime/significance_field.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

using namespace v4;

namespace {

struct HarborRec {
    uint32_t w; // 0=calm, 1=neutral, 2=storm
    uint32_t t; // 0=low, 1=mid, 2=high
    uint32_t idx;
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

static bool is_single_factor(uint32_t w, uint32_t t) {
    return (w != 1u && t == 1u) || (w == 1u && t != 1u);
}

static bool is_corner(uint32_t w, uint32_t t) {
    return (w != 1u && t != 1u);
}

static const char* cell_name(uint32_t w, uint32_t t) {
    static const char* W[3] = {"calm", "neutral", "storm"};
    static const char* T[3] = {"low", "mid", "high"};
    static char buf[32];
    std::snprintf(buf, sizeof(buf), "%s+%s", W[w % 3u], T[t % 3u]);
    return buf;
}

static float dot256(const float* a, const float* b) {
    double s = 0.0;
    for (uint32_t i = 0; i < V4_DIM; ++i) s += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    return static_cast<float>(s);
}

struct RunSummary {
    int n_seeds = 0;
    double mean_bops = 0.0;
    double bs_active_rate = 0.0;
    double cf_active_rate = 0.0;
    double cf_inq_rate = 0.0;
    double corner_hit_rate = 0.0;
    double storm_high_hit_rate = 0.0;
    double storm_high_err_before = 0.0;
    double storm_high_err_after_cf = 0.0;
    double storm_high_err_after_rand = 0.0;
    std::string sample_top_cell;
};

static double eval_storm_high_err(const SignificanceField& sf, const std::vector<HarborRec>& recs) {
    double err_sum = 0.0;
    int cnt = 0;
    for (const auto& r : recs) {
        if (r.w == 2u && r.t == 2u && r.idx >= 12u) { // held-out 4 storm+high paraphrases
            float pred[V4_DIM]{}, str = 0.0f, cb = 0.0f;
            if (sf.query_interpretation(r.prev, 1u, 1u, pred, str, cb, nullptr, false)) {
                const float c = sf.centered_cosine(pred, r.curr, 1u, 1u);
                err_sum += (1.0 - static_cast<double>(c));
            } else {
                err_sum += 1.0;
            }
            ++cnt;
        }
    }
    return cnt > 0 ? (err_sum / cnt) : 1.0;
}

} // namespace

int main() {
    std::vector<HarborRec> recs;
    if (!load_harbor("/mnt/work/v4_scratch/c10_wave13_prose/wave13c_harbor_256.bin", recs)) {
        std::fprintf(stderr, "Failed to load wave13c_harbor_256.bin\n");
        return 1;
    }

    // Compute cell centroids for unlabeled nearest-neighbor readout of query_z256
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
        if (cell_cnt[cid] > 0) {
            for (uint32_t d = 0; d < V4_DIM; ++d) cell_mu[cid][d] /= static_cast<float>(cell_cnt[cid]);
            double n2 = 0.0;
            for (uint32_t d = 0; d < V4_DIM; ++d) n2 += static_cast<double>(cell_mu[cid][d]) * cell_mu[cid][d];
            const float inv = 1.0f / static_cast<float>(std::sqrt(n2) + 1e-12);
            for (uint32_t d = 0; d < V4_DIM; ++d) cell_mu[cid][d] *= inv;
        }
    }

    auto run_cond = [&](bool include_corners) -> RunSummary {
        RunSummary sum{};
        sum.n_seeds = 8;
        for (int seed = 0; seed < sum.n_seeds; ++seed) {
            SignificanceConfig cfg{};
            cfg.mode = SigLawMode::META_AUTO;
            cfg.c08_self_dev = true;
            cfg.c09_func_geom = true;
            cfg.enable_tension_dynamics = true;
            cfg.enable_native_conflict = false;
            cfg.inquiry_threshold = 0.18f;
            cfg.sham_seed = 13000u + static_cast<uint32_t>(seed) * 97u;
            SignificanceField sf(cfg);

            // Build training sequence (train indices 0..11; 12..15 held out!)
            std::vector<const HarborRec*> pool;
            for (const auto& r : recs) {
                if (r.idx >= 12u) continue;
                if (is_single_factor(r.w, r.t)) pool.push_back(&r);
                else if (include_corners && is_corner(r.w, r.t)) pool.push_back(&r);
            }
            // Deterministic permutation per seed
            uint64_t rng = 0x9E3779B97F4A7C15ULL ^ static_cast<uint64_t>(seed + 1) * 0xBF58476D1CE4E5B9ULL;
            auto next_u64 = [&]() {
                rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng;
            };
            uint64_t t_ms = 100ULL, seq = 1ULL;
            const int passes = include_corners ? 2 : 4; // ~192 transitions in both conditions
            for (int p = 0; p < passes; ++p) {
                for (size_t i = pool.size(); i > 1; --i) {
                    size_t j = static_cast<size_t>(next_u64() % i);
                    std::swap(pool[i - 1], pool[j]);
                }
                for (const HarborRec* r : pool) {
                    sf.observe_transition(r->prev, r->curr, 1u, 1u, 1u, 1u, false, 0.0f, t_ms, seq++);
                    t_ms += 250ULL;
                }
            }

            // Pure silence consolidation & counterfactual support-hole scan
            for (int s = 0; s < 240; ++s) {
                t_ms += 100ULL;
                (void)sf.maybe_retrograde_sweep(t_ms, seq);
            }
            auto st = sf.stats();
            sum.mean_bops += static_cast<double>(st.c09_bilin_ops);
            if (st.c09_blind_spot_active) sum.bs_active_rate += 1.0;
            if (st.c10_cf_hole_active) sum.cf_active_rate += 1.0;

            const double err_before = eval_storm_high_err(sf, recs);
            sum.storm_high_err_before += err_before;

            // Fork a yoked random copy before inquiry!
            std::vector<uint8_t> snap;
            sf.serialize(snap);
            SignificanceField sf_rand(cfg);
            sf_rand.deserialize(snap.data(), snap.size());

            // Query native inquiry on live V4SF v15 (allow I88 to exhaust its bounded 3 asks first if both active,
            // then observe I96 counterfactual inquiry origin == 2!)
            NativeInquiryProposal prop{};
            for (int q_try = 0; q_try < 5; ++q_try) {
                t_ms += 500ULL;
                auto p_try = sf.query_native_inquiry(t_ms, 1u, 1u, seq);
                if (p_try.wants_to_inquire && p_try.inquiry_origin == 2u) {
                    prop = p_try;
                    break;
                }
            }
            if (prop.wants_to_inquire && prop.inquiry_origin == 2u) {
                sum.cf_inq_rate += 1.0;
                // Find which of the 9 real-prose cells matches query_z256 in centered coordinates!
                // Note: I96 emits a counterfactual corner direction (+-v_a +- v_b); check both +q and -q alignment
                // against centered cell centroids, OR direct signed centered cosine!
                int best_cid = -1;
                float best_cos = -1e9f;
                for (int cid = 0; cid < 9; ++cid) {
                    const float c = sf.centered_cosine(prop.query_z256, cell_mu[cid], 1u, 1u);
                    if (c > best_cos) { best_cos = c; best_cid = cid; }
                }
                const uint32_t bw = static_cast<uint32_t>(best_cid / 3);
                const uint32_t bt = static_cast<uint32_t>(best_cid % 3);
                if (seed == 0) sum.sample_top_cell = cell_name(bw, bt);
                if (is_corner(bw, bt)) sum.corner_hit_rate += 1.0;
                if (bw == 2u && bt == 2u) sum.storm_high_hit_rate += 1.0;

                // World answers the inquiry with 12 real prose examples from the queried cell (and matched budget random cell for yoked)
                for (const auto& r : recs) {
                    if (r.idx < 12u && r.w == bw && r.t == bt) {
                        sf.observe_transition(r.prev, r.curr, 1u, 1u, 1u, 1u, false, 0.0f, t_ms, seq++);
                        t_ms += 250ULL;
                    }
                }
                for (int s = 0; s < 80; ++s) { t_ms += 100ULL; (void)sf.maybe_retrograde_sweep(t_ms, seq); }

                const int rcid = static_cast<int>(next_u64() % 9ULL);
                const uint32_t rw = static_cast<uint32_t>(rcid / 3), rt = static_cast<uint32_t>(rcid % 3);
                uint64_t t_r = t_ms, seq_r = seq;
                for (const auto& r : recs) {
                    if (r.idx < 12u && r.w == rw && r.t == rt) {
                        sf_rand.observe_transition(r.prev, r.curr, 1u, 1u, 1u, 1u, false, 0.0f, t_r, seq_r++);
                        t_r += 250ULL;
                    }
                }
                for (int s = 0; s < 80; ++s) { t_r += 100ULL; (void)sf_rand.maybe_retrograde_sweep(t_r, seq_r); }
            }
            sum.storm_high_err_after_cf += eval_storm_high_err(sf, recs);
            sum.storm_high_err_after_rand += eval_storm_high_err(sf_rand, recs);
        }
        const double inv = 1.0 / sum.n_seeds;
        sum.mean_bops *= inv;
        sum.bs_active_rate *= inv;
        sum.cf_active_rate *= inv;
        sum.cf_inq_rate *= inv;
        sum.corner_hit_rate *= inv;
        sum.storm_high_hit_rate *= inv;
        sum.storm_high_err_before *= inv;
        sum.storm_high_err_after_cf *= inv;
        sum.storm_high_err_after_rand *= inv;
        return sum;
    };

    auto s_unvis = run_cond(false);
    auto s_expl  = run_cond(true);

    std::printf("=== Campaign 10 Wave 13C: Live V4SF v15 I96 Counterfactual Inquiry on Real Qwen3 Prose (Coastal Harbor) ===\n");
    std::printf("%-28s | bOps | I88_BS | I96_Hole | I96_Inq | CornerHit | ErrPre | ErrCF  | ErrRnd | SampleCell\n", "Condition");
    std::printf("%-28s | %4.2f | %5.1f%% | %7.1f%% | %6.1f%% | %8.1f%% | %.4f | %.4f | %.4f | %s\n",
                "SINGLE_FACTOR_UNVISITED", s_unvis.mean_bops, 100.0 * s_unvis.bs_active_rate,
                100.0 * s_unvis.cf_active_rate, 100.0 * s_unvis.cf_inq_rate,
                100.0 * s_unvis.corner_hit_rate, s_unvis.storm_high_err_before,
                s_unvis.storm_high_err_after_cf, s_unvis.storm_high_err_after_rand,
                s_unvis.sample_top_cell.empty() ? "-" : s_unvis.sample_top_cell.c_str());
    std::printf("%-28s | %4.2f | %5.1f%% | %7.1f%% | %6.1f%% | %8.1f%% | %.4f | %.4f | %.4f | %s\n",
                "ALL_CORNERS_EXPLORED_CTRL", s_expl.mean_bops, 100.0 * s_expl.bs_active_rate,
                100.0 * s_expl.cf_active_rate, 100.0 * s_expl.cf_inq_rate,
                100.0 * s_expl.corner_hit_rate, s_expl.storm_high_err_before,
                s_expl.storm_high_err_after_cf, s_expl.storm_high_err_after_rand,
                s_expl.sample_top_cell.empty() ? "-" : s_expl.sample_top_cell.c_str());

    std::ofstream ofs("docs/campaign10_evidence/wave13c_real_prose_cf_inquiry.json");
    ofs << "{\n"
        << "  \"campaign\": \"C10_Wave13C_Live_I96_RealProse_Harbor\",\n"
        << "  \"embed_model\": \"Qwen3-Embedding-0.6B\",\n"
        << "  \"n_seeds\": 8,\n"
        << "  \"single_factor_unvisited\": {\n"
        << "    \"mean_bops\": " << s_unvis.mean_bops << ",\n"
        << "    \"i88_bs_rate\": " << s_unvis.bs_active_rate << ",\n"
        << "    \"i96_hole_rate\": " << s_unvis.cf_active_rate << ",\n"
        << "    \"i96_inq_rate\": " << s_unvis.cf_inq_rate << ",\n"
        << "    \"corner_hit_rate\": " << s_unvis.corner_hit_rate << ",\n"
        << "    \"storm_high_hit_rate\": " << s_unvis.storm_high_hit_rate << ",\n"
        << "    \"storm_high_err_before\": " << s_unvis.storm_high_err_before << ",\n"
        << "    \"storm_high_err_after_cf\": " << s_unvis.storm_high_err_after_cf << ",\n"
        << "    \"storm_high_err_after_rand\": " << s_unvis.storm_high_err_after_rand << ",\n"
        << "    \"sample_top_cell\": \"" << s_unvis.sample_top_cell << "\"\n"
        << "  },\n"
        << "  \"all_corners_explored_ctrl\": {\n"
        << "    \"mean_bops\": " << s_expl.mean_bops << ",\n"
        << "    \"i88_bs_rate\": " << s_expl.bs_active_rate << ",\n"
        << "    \"i96_hole_rate\": " << s_expl.cf_active_rate << ",\n"
        << "    \"i96_inq_rate\": " << s_expl.cf_inq_rate << ",\n"
        << "    \"corner_hit_rate\": " << s_expl.corner_hit_rate << ",\n"
        << "    \"storm_high_err_before\": " << s_expl.storm_high_err_before << ",\n"
        << "    \"storm_high_err_after_cf\": " << s_expl.storm_high_err_after_cf << ",\n"
        << "    \"storm_high_err_after_rand\": " << s_expl.storm_high_err_after_rand << "\n"
        << "  }\n"
        << "}\n";
    return 0;
}
