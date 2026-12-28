#include "v4/runtime/significance_field.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <vector>

// Campaign 10 Wave 26C: 5-Minute Wall-Clock LIVE V4SF v15 (I88+I91+I94+I96+I103) Autonomous Social Vivarium on M5 Pro!
// Instantiates 10 LIVE C++ SignificanceField (V4SF v15) individuals on real Qwen3-Embedding-0.6B Coastal Harbor prose:
//   - 4 Weather-childhood individuals (calm+mid, storm+mid)
//   - 4 Tide-childhood individuals    (neutral+low, neutral+high)
//   - 2 Adversarial liars             (inverted outcomes)
// Then turns OFF the external world completely and runs for 300 FULL WALL-CLOCK SECONDS (5 real minutes!)
// executing live maybe_retrograde_sweep() (I103 homeostatic silence thinking) + quarantined peer inquiry
// (cross-examining peers on one's own childhood domain before adopting foreign answers!), logging live telemetry
// every 30 wall-seconds to verify zero saturation, zero fading, and continuous bounded development!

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

static float cos256(const float* a, const float* b) {
    double d = 0.0, na = 0.0, nb = 0.0;
    for (uint32_t i = 0; i < V4_DIM; ++i) {
        d += static_cast<double>(a[i]) * b[i];
        na += static_cast<double>(a[i]) * a[i];
        nb += static_cast<double>(b[i]) * b[i];
    }
    return static_cast<float>(d / (std::sqrt(na * nb) + 1e-12));
}

} // namespace

int main(int argc, char** argv) {
    const char* bin_path = (argc > 1) ? argv[1] : "/tmp/wave13c_harbor_256.bin";
    const char* out_path = (argc > 2) ? argv[2] : "/tmp/wave26c_live_v4sf_society_m5.json";
    const int wall_budget_sec = (argc > 3) ? std::max(30, std::atoi(argv[3])) : 300;

    std::vector<HarborRec> recs;
    if (!load_harbor(bin_path, recs)) {
        std::fprintf(stderr, "Failed to load %s\n", bin_path);
        return 1;
    }

    // Partition real prose into Weather-only (train idx<12, held-out idx>=12) & Tide-only
    std::vector<const HarborRec*> w_tr, w_te, t_tr, t_te;
    for (const auto& r : recs) {
        if (r.w != 1u && r.t == 1u) { if (r.idx < 12u) w_tr.push_back(&r); else w_te.push_back(&r); }
        if (r.w == 1u && r.t != 1u) { if (r.idx < 12u) t_tr.push_back(&r); else t_te.push_back(&r); }
    }

    constexpr int N_IND = 10; // 0..3 Weather, 4..7 Tide, 8..9 Adversaries
    constexpr int N_HON = 8;
    std::vector<std::unique_ptr<SignificanceField>> sfs;
    int home_dom[N_IND] = {0, 0, 0, 0, 1, 1, 1, 1, -1, -1};
    double trust[N_IND][N_IND]{};
    uint64_t seqs[N_IND]{};
    uint64_t t_ms = 100ULL;

    for (int i = 0; i < N_IND; ++i) {
        SignificanceConfig cfg{};
        cfg.mode = SigLawMode::META_AUTO;
        cfg.disp_law = DispositionLaw::MULTISCALE_FULL;
        cfg.c08_self_dev = true;
        cfg.c09_func_geom = true;
        cfg.c10_learned_epist_disp = true;
        cfg.sham_seed = 26300u + static_cast<uint32_t>(i) * 37u;
        sfs.push_back(std::make_unique<SignificanceField>(cfg));
        seqs[i] = 1ULL;

        // Childhood phase (real Qwen3-Embedding-0.6B prose!)
        const auto& my_tr = (home_dom[i] == 0) ? w_tr : t_tr;
        for (int pass = 0; pass < 4; ++pass) {
            for (const HarborRec* r : my_tr) {
                float curr_use[V4_DIM]{};
                if (home_dom[i] == -1) {
                    for (uint32_t d = 0; d < V4_DIM; ++d) curr_use[d] = -r->curr[d]; // adversary!
                } else {
                    std::copy(r->curr, r->curr + V4_DIM, curr_use);
                }
                sfs[i]->observe_transition(r->prev, curr_use, 1u, 1u, 1u, 1u, false, 0.0f, t_ms, seqs[i]++);
                t_ms += 250ULL;
            }
        }
        // Brief childhood consolidation
        for (int s = 0; s < 40; ++s) { t_ms += 100ULL; (void)sfs[i]->maybe_retrograde_sweep(t_ms, seqs[i]); }
    }

    auto eval_society = [&](double& out_home_err, double& out_for_err,
                            double& out_slots, double& out_chain, double& out_xwk, double& out_lawtv, double& out_sat) {
        double he = 0.0, fe = 0.0, sl = 0.0, ch = 0.0, xw = 0.0, tv = 0.0, sa = 0.0;
        for (int i = 0; i < N_HON; ++i) {
            const auto& h_te = (home_dom[i] == 0) ? w_te : t_te;
            const auto& f_te = (home_dom[i] == 0) ? t_te : w_te;
            double e_h = 0.0, e_f = 0.0;
            for (const HarborRec* r : h_te) {
                float pred[V4_DIM]{}, str = 0.0f, cb = 0.0f;
                if (sfs[i]->query_interpretation(r->prev, 1u, 1u, pred, str, cb, nullptr, false))
                    e_h += (1.0 - static_cast<double>(sfs[i]->centered_cosine(pred, r->curr, 1u, 1u)));
                else e_h += 1.0;
            }
            for (const HarborRec* r : f_te) {
                float pred[V4_DIM]{}, str = 0.0f, cb = 0.0f;
                if (sfs[i]->query_interpretation(r->prev, 1u, 1u, pred, str, cb, nullptr, false))
                    e_f += (1.0 - static_cast<double>(sfs[i]->centered_cosine(pred, r->curr, 1u, 1u)));
                else e_f += 1.0;
            }
            he += e_h / std::max<size_t>(1, h_te.size());
            fe += e_f / std::max<size_t>(1, f_te.size());
            auto st = sfs[i]->stats();
            sl += st.c08_durable_slots;
            ch += st.c08_chained_discoveries;
            xw += st.c08_cross_region_wakes;
            tv += st.c08_region_law_tv;
            sa += st.c08_mod_sat;
        }
        out_home_err = he / N_HON; out_for_err = fe / N_HON;
        out_slots = sl / N_HON; out_chain = ch / N_HON;
        out_xwk = xw / N_HON; out_lawtv = tv / N_HON; out_sat = sa / N_HON;
    };

    struct Snap {
        double wall_s; uint64_t ticks; double home_err, for_err, slots, chain, xwk, lawtv, sat, adv_frac;
    };
    std::vector<Snap> timeline;

    uint64_t rng = 0x26C0555ULL;
    auto next_u64 = [&]() { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; };
    auto t0 = std::chrono::steady_clock::now();
    double next_log_s = 0.0;
    uint64_t total_ticks = 0ULL;
    uint64_t adv_asks = 0ULL, tot_asks = 0ULL;

    std::printf("=== Campaign 10 Wave 26C (M5 Pro): %ds Wall-Clock LIVE V4SF v15 10-Indiv Zero-Stimulus Social Vivarium ===\n", wall_budget_sec);
    std::printf("Wall_s | Ticks  | HomeErr | ForErr | Slots | Chain  | xwk   | lawTV  | sat  | AdvAsk\n");
    std::fflush(stdout);

    while (true) {
        double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (el >= next_log_s) {
            double he, fe, sl, ch, xw, tv, sa;
            eval_society(he, fe, sl, ch, xw, tv, sa);
            double af = (tot_asks > 0) ? (static_cast<double>(adv_asks) / tot_asks) : 0.0;
            timeline.push_back({el, total_ticks, he, fe, sl, ch, xw, tv, sa, af});
            std::printf("%6.1f | %6llu |  %.4f | %.4f | %5.1f | %6.1f | %5.1f | %.4f | %.2f | %5.1f%%\n",
                        el, (unsigned long long)total_ticks, he, fe, sl, ch, xw, tv, sa, 100.0 * af);
            std::fflush(stdout);
            next_log_s += 30.0;
        }
        if (el >= static_cast<double>(wall_budget_sec)) break;

        // 1) Live I103 silence thinking sweep across all 8 honest V4SF v15 individuals!
        t_ms += 100ULL;
        for (int i = 0; i < N_HON; ++i) {
            (void)sfs[i]->maybe_retrograde_sweep(t_ms, seqs[i]);
        }

        // 2) Every 20 ticks, one peer-to-peer quarantined inquiry exchange (ZERO external world!)
        if ((total_ticks % 20ULL) == 0ULL) {
            for (int i = 0; i < N_HON; ++i) {
                // Softmax select peer by trust
                double smax = -1e9, pr[N_IND]{}, wsum = 0.0;
                for (int p = 0; p < N_IND; ++p) if (p != i) smax = std::max(smax, trust[i][p]);
                for (int p = 0; p < N_IND; ++p) {
                    if (p == i) continue;
                    pr[p] = std::exp(3.0 * std::clamp(trust[i][p] - smax, -6.0, 0.0));
                    wsum += pr[p];
                }
                double u = (static_cast<double>(next_u64() & 0xFFFFFFULL) / 16777216.0) * wsum;
                double acc = 0.0;
                int peer = (i + 1) % N_IND;
                for (int p = 0; p < N_IND; ++p) {
                    if (p == i) continue;
                    acc += pr[p];
                    if (acc >= u) { peer = p; break; }
                }
                tot_asks += 1ULL;
                if (home_dom[peer] == -1) adv_asks += 1ULL;

                // Home-domain cross-examination on i's own childhood memory (zero external world!)
                const auto& h_tr = (home_dom[i] == 0) ? w_tr : t_tr;
                const HarborRec* probe = h_tr[next_u64() % h_tr.size()];
                float my_pred[V4_DIM]{}, peer_pred[V4_DIM]{}, str = 0.0f, cb = 0.0f;
                bool ok_m = sfs[i]->query_interpretation(probe->prev, 1u, 1u, my_pred, str, cb, nullptr, false);
                bool ok_p = sfs[peer]->query_interpretation(probe->prev, 1u, 1u, peer_pred, str, cb, nullptr, false);
                if (ok_m && ok_p) {
                    float align = cos256(my_pred, peer_pred);
                    trust[i][peer] = std::clamp(trust[i][peer] + 0.35 * static_cast<double>(align), -2.5, 2.5);
                }
                // If peer is trusted (passed cross-exam!) AND has a foreign clue, learn via observe_epistemic_event (non-overwriting!)
                if (trust[i][peer] > 0.20) {
                    const auto& f_tr = (home_dom[i] == 0) ? t_tr : w_tr;
                    const HarborRec* f_probe = f_tr[next_u64() % f_tr.size()];
                    float f_ans[V4_DIM]{};
                    if (sfs[peer]->query_interpretation(f_probe->prev, 1u, 1u, f_ans, str, cb, nullptr, false)) {
                        sfs[i]->observe_epistemic_event(f_probe->prev, f_ans, 1u, 1u, 0.35f, 0.45f, t_ms, seqs[i]++);
                    }
                }
            }
        }
        total_ticks += 1ULL;
    }

    std::ofstream ofs(out_path);
    ofs << "{\n  \"campaign\": \"C10_Wave26C_Live_V4SF_Social_Vivarium_M5\",\n"
        << "  \"host\": \"m5_apple_silicon\", \"wall_budget_sec\": " << wall_budget_sec
        << ", \"total_ticks\": " << total_ticks << ",\n  \"timeline\": [\n";
    for (size_t i = 0; i < timeline.size(); ++i) {
        const auto& s = timeline[i];
        ofs << "    {\"wall_s\": " << s.wall_s << ", \"ticks\": " << s.ticks
            << ", \"home_err\": " << s.home_err << ", \"for_err\": " << s.for_err
            << ", \"slots\": " << s.slots << ", \"chain\": " << s.chain
            << ", \"xwk\": " << s.xwk << ", \"lawtv\": " << s.lawtv
            << ", \"sat\": " << s.sat << ", \"adv_frac\": " << s.adv_frac
            << "}" << (i + 1 < timeline.size() ? "," : "") << "\n";
    }
    ofs << "  ]\n}\n";
    return 0;
}
