#include "so04_apparatus.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using namespace exp0012;

namespace {

// ============================================================================
// EXP-0012 SO-05 Wave 2B — S2->S3 Bridge Exploratory Pilot
// Real local character-trigram D=64 continuous feature streams from:
//   Port 0 (Familiar):   VISION.md consecutive chunks
//   Port 1 (Learnable):  ROADMAP.md consecutive chunks
//   Port 2 (Noisy-TV):   THEORY.md transition-shuffled chunks
// Projected via fixed random W_proj (4 x 64) into SO04_F12_Quiet (N=16,384).
// ============================================================================

constexpr int FEAT_DIM = 64;

inline std::vector<std::array<float, FEAT_DIM>> extract_doc_chunks(const std::string& path, size_t chunk_chars = 120) {
    std::ifstream ifs(path);
    if (!ifs) {
        std::cerr << "ERROR: cannot open " << path << "\n";
        return {};
    }
    std::ostringstream ss;
    ss << ifs.rdbuf();
    std::string text = ss.str();

    std::vector<std::array<float, FEAT_DIM>> chunks;
    for (size_t pos = 0; pos + 20 < text.size(); pos += chunk_chars) {
        size_t len = std::min(chunk_chars, text.size() - pos);
        std::array<float, FEAT_DIM> vec{};
        for (size_t i = 0; i + 2 < len; ++i) {
            uint32_t c0 = static_cast<uint8_t>(text[pos + i]);
            uint32_t c1 = static_cast<uint8_t>(text[pos + i + 1]);
            uint32_t c2 = static_cast<uint8_t>(text[pos + i + 2]);
            uint32_t h = (c0 * 1315423911u) ^ (c1 * 2654435761u) ^ (c2 * 97531u);
            vec[h % FEAT_DIM] += 1.0f;
        }
        float norm = 0.0f;
        for (float x : vec) norm += x * x;
        norm = std::sqrt(std::max(1e-8f, norm));
        for (float& x : vec) x /= norm;
        chunks.push_back(vec);
    }
    return chunks;
}

struct RandomProj4x64 {
    std::array<std::array<float, FEAT_DIM>, 4> W{};
    void init(uint64_t seed) {
        Rng r(seed);
        for (int k = 0; k < 4; ++k) {
            for (int d = 0; d < FEAT_DIM; ++d) {
                W[k][d] = r.uniform_f(-1.0f, 1.0f);
            }
        }
    }
    // Maps D=64 feature vector to normalized 4-channel temporal mixture (sum == 1.0, matched dose!)
    std::array<float, 4> project(const std::array<float, FEAT_DIM>& v) const {
        std::array<float, 4> logits{};
        float mx = -1e9f;
        for (int k = 0; k < 4; ++k) {
            float s = 0.0f;
            for (int d = 0; d < FEAT_DIM; ++d) s += W[k][d] * v[d];
            logits[k] = s * 3.0f; // sharpen slightly while remaining continuous mixture
            mx = std::max(mx, logits[k]);
        }
        std::array<float, 4> p{};
        float sum = 0.0f;
        for (int k = 0; k < 4; ++k) {
            p[k] = std::exp(logits[k] - mx);
            sum += p[k];
        }
        for (int k = 0; k < 4; ++k) p[k] /= std::max(1e-8f, sum);
        return p;
    }
};

inline void inject_mixed_cue(const So02Graph& g, So04State& st, const std::array<float, 4>& mix, uint32_t t_rel) {
    for (int k = 0; k < 4; ++k) {
        if (mix[k] > 0.01f) {
            inject_so04_cue(g, st, k, t_rel, mix[k]);
        }
    }
}

struct PortDynConfig {
    std::string name = "LP_Hab";
    bool use_lp = true;
    bool allow_rest = true;
    float alpha_fast = 0.55f;
    float alpha_slow = 0.06f;
    float lp_deadzone = 0.002f;
    float hab_gain = 0.22f;
    float hab_cap = 0.65f;
    float hab_lp_supp = 120.0f;
    float hab_decay_idle = 0.004f;
    float dishab_gain = 10.0f;
    float fat_gain = 0.025f;
    float fat_recov = 0.12f;
    float I_base = 0.26f;
    float g_lp = 45.0f;
    float g_nov = 0.20f;
    float g_hab = 0.48f;
    float g_fat = 0.25f;
    float g_lat = 0.65f;
    float noise_amp = 0.022f;
    float th_act = 0.19f;
};

struct PortDynState {
    std::array<float, 3> P{0,0,0};
    std::array<float, 3> exp_fast{0,0,0}, sum_fast{0,0,0};
    std::array<float, 3> exp_slow{0,0,0}, sum_slow{0,0,0};
    std::array<float, 3> pe_fast{0,0,0}, pe_slow{0,0,0};
    std::array<float, 3> lp{0,0,0}, hab{0,0,0};
    float fat_rest = 0.0f;
};

inline int select_port_continuous(PortDynState& ps, const PortDynConfig& pc, Rng& rng) {
    for (int p = 0; p < 3; ++p) ps.P[p] *= 0.35f;
    for (int t = 0; t < 24; ++t) {
        std::array<float, 3> P_next{};
        for (int p = 0; p < 3; ++p) {
            float lat = 0.0f;
            for (int q = 0; q < 3; ++q) if (q != p) lat += std::max(0.0f, ps.P[q]);
            float lp_term = pc.use_lp ? (pc.g_lp * ps.lp[p]) : 0.0f;
            float nov_term = pc.g_nov * ps.pe_fast[p];
            float eta = rng.uniform_f(-pc.noise_amp, pc.noise_amp);
            float drive = pc.I_base + lp_term + nov_term
                        - pc.g_hab * ps.hab[p]
                        - (pc.allow_rest ? pc.g_fat * ps.fat_rest : 0.0f)
                        - pc.g_lat * lat + eta;
            float fire = (drive > 0.0f) ? std::tanh(2.2f * drive) : 0.0f;
            P_next[p] = std::clamp(0.70f * ps.P[p] + 0.30f * fire, 0.0f, 1.0f);
        }
        ps.P = P_next;
    }
    int best = -1;
    float best_v = pc.th_act;
    for (int p = 0; p < 3; ++p) if (ps.P[p] > best_v) { best_v = ps.P[p]; best = p; }
    return (best >= 0) ? best : 3;
}

inline void update_port_traces_cont(PortDynState& ps, const PortDynConfig& pc, int port, float ep_nov) {
    if (port >= 0 && port < 3) {
        ps.exp_fast[port] = (1.0f - pc.alpha_fast) * ps.exp_fast[port] + pc.alpha_fast;
        ps.sum_fast[port] = (1.0f - pc.alpha_fast) * ps.sum_fast[port] + pc.alpha_fast * ep_nov;
        ps.pe_fast[port]  = ps.sum_fast[port] / std::max(1e-4f, ps.exp_fast[port]);
        ps.exp_slow[port] = (1.0f - pc.alpha_slow) * ps.exp_slow[port] + pc.alpha_slow;
        ps.sum_slow[port] = (1.0f - pc.alpha_slow) * ps.sum_slow[port] + pc.alpha_slow * ep_nov;
        ps.pe_slow[port]  = ps.sum_slow[port] / std::max(1e-4f, ps.exp_slow[port]);

        float lp_gate  = std::clamp((ps.exp_fast[port] - 0.45f) / 0.25f, 0.0f, 1.0f);
        float hab_gate = std::clamp((ps.exp_fast[port] - 0.72f) / 0.20f, 0.0f, 1.0f);
        ps.lp[port] = lp_gate * std::max(0.0f, ps.pe_slow[port] - ps.pe_fast[port] - pc.lp_deadzone);

        float up_surprise = lp_gate * std::max(0.0f, ps.pe_fast[port] - ps.pe_slow[port] - 0.015f);
        if (up_surprise > 0.0f) {
            ps.hab[port] = std::max(0.0f, ps.hab[port] * (1.0f - std::min(0.85f, pc.dishab_gain * up_surprise)));
        }
        float suppress = std::min(1.0f, pc.hab_lp_supp * ps.lp[port] + 45.0f * up_surprise);
        float hab_inc = hab_gate * pc.hab_gain * std::max(0.0f, 1.0f - suppress);
        ps.hab[port] = std::clamp(ps.hab[port] + hab_inc, 0.0f, pc.hab_cap);
        for (int q = 0; q < 3; ++q) if (q != port) ps.hab[q] = std::max(0.0f, ps.hab[q] - pc.hab_decay_idle);
        ps.fat_rest = std::min(1.0f, ps.fat_rest + pc.fat_gain);
    } else {
        ps.fat_rest = std::max(0.0f, ps.fat_rest - pc.fat_recov);
        for (int q = 0; q < 3; ++q) ps.hab[q] = std::max(0.0f, ps.hab[q] - 1.5f * pc.hab_decay_idle);
    }
}

struct DocStreams {
    std::vector<std::array<float, 4>> p0_seq; // VISION.md consecutive
    std::vector<std::array<float, 4>> p1_seq; // ROADMAP.md consecutive
    std::vector<std::array<float, 4>> p2_seq; // THEORY.md shuffled transitions
    size_t idx0 = 0, idx1 = 0, idx2 = 0;
};

inline float run_s3_episode(const So02Graph& g, So04State& st, const So04Config& cfg,
                            PersistentPool& pool, int port, DocStreams& docs,
                            Rng& world_rng, uint64_t& step_seed,
                            So02Intervention iv = So02Intervention::NONE) {
    std::array<float, 4> x_mix{}, y_mix{};
    uint32_t y_start = 60;
    if (port == 0 && docs.p0_seq.size() >= 2) {
        size_t i = docs.idx0 % (docs.p0_seq.size() - 1);
        x_mix = docs.p0_seq[i];
        y_mix = docs.p0_seq[i + 1];
        docs.idx0++;
    } else if (port == 1 && docs.p1_seq.size() >= 2) {
        size_t i = docs.idx1 % (docs.p1_seq.size() - 1);
        x_mix = docs.p1_seq[i];
        y_mix = docs.p1_seq[i + 1];
        docs.idx1++;
    } else if (port == 2 && docs.p2_seq.size() >= 2) {
        size_t i0 = world_rng.next_u32() % docs.p2_seq.size();
        size_t i1 = world_rng.next_u32() % docs.p2_seq.size();
        x_mix = docs.p2_seq[i0];
        y_mix = docs.p2_seq[i1];
        y_start = 48 + (world_rng.next_u32() % 25);
        docs.idx2++;
    }

    double nov_sum = 0.0;
    int nov_cnt = 0;
    for (uint32_t t_rel = 0; t_rel < 160; ++t_rel) {
        if (port != 3) {
            if (t_rel <= 16) inject_mixed_cue(g, st, x_mix, t_rel);
            if (t_rel >= y_start && t_rel <= y_start + 16) inject_mixed_cue(g, st, y_mix, t_rel - y_start);
        }
        step_so04(g, st, cfg, pool, iv, step_seed++);

        if (t_rel >= y_start + 12 && t_rel <= y_start + 35) {
            double s_nov = 0.0;
            int c_a = 0;
            for (uint32_t i = 0; i < g.N; ++i) {
                if (g.role[i] >= 1 && g.role[i] <= 4) { s_nov += st.s3.nu_nov[i]; ++c_a; }
            }
            if (c_a > 0) { nov_sum += s_nov / c_a; ++nov_cnt; }
        }
    }
    return (nov_cnt > 0) ? static_cast<float>(nov_sum / nov_cnt) : 0.0f;
}

enum class BaselinePolicy { EMERGENT, UNIFORM_RANDOM };

inline std::array<double, 4> run_s3_phase(const So02Graph& g, So04State& st, const So04Config& cfg,
                                          PersistentPool& pool, PortDynState& ps, const PortDynConfig& pc,
                                          DocStreams& docs, BaselinePolicy pol, int num_ep,
                                          Rng& ar, Rng& wr, uint64_t& ss,
                                          So02Intervention iv = So02Intervention::NONE,
                                          std::array<double, 4>* l0_15 = nullptr,
                                          std::array<double, 4>* p16_39 = nullptr) {
    std::array<double, 4> cnt{0,0,0,0};
    if (l0_15) *l0_15 = {0,0,0,0};
    if (p16_39) *p16_39 = {0,0,0,0};
    for (int ep = 0; ep < num_ep; ++ep) {
        int port = (pol == BaselinePolicy::EMERGENT)
                 ? select_port_continuous(ps, pc, ar)
                 : static_cast<int>(ar.next_u32() % 4);
        float nov = run_s3_episode(g, st, cfg, pool, port, docs, wr, ss, iv);
        update_port_traces_cont(ps, pc, port, nov);
        cnt[port] += 1.0 / num_ep;
        if (l0_15 && ep < 16) (*l0_15)[port] += 1.0 / 16.0;
        if (p16_39 && ep >= 16) (*p16_39)[port] += 1.0 / std::max(1, num_ep - 16);
    }
    return cnt;
}

} // namespace

int main(int argc, char** argv) {
    std::string out_path = "runs/so05_disc/s3_pilot_results.json";
    bool diag = false;
    for (int a = 1; a < argc; ++a) {
        if (std::string(argv[a]) == "--out" && a + 1 < argc) out_path = argv[++a];
        else if (std::string(argv[a]) == "--diag") diag = true;
    }
    std::filesystem::create_directories(std::filesystem::path(out_path).parent_path());

    auto c_vis = extract_doc_chunks("../../VISION.md", 120);
    auto c_rm  = extract_doc_chunks("../../ROADMAP.md", 120);
    auto c_th  = extract_doc_chunks("../../THEORY.md", 120);
    std::cout << "Loaded chunks: VISION=" << c_vis.size() << " ROADMAP=" << c_rm.size() << " THEORY=" << c_th.size() << "\n";

    PersistentPool pool(12, true);
    So04Config cfg = make_so04_config(So04Family::SO04_F12_QUIET);

    if (diag) {
        uint64_t seed = 4001ULL;
        auto g = build_so02_graph(16384, 1, seed);
        RandomProj4x64 proj; proj.init(seed ^ 0x533033ULL);
        DocStreams docs;
        for (auto& v : c_vis) docs.p0_seq.push_back(proj.project(v));
        for (auto& v : c_rm)  docs.p1_seq.push_back(proj.project(v));
        for (auto& v : c_th)  docs.p2_seq.push_back(proj.project(v));

        for (int port = 0; port < 3; ++port) {
            So04State st; st.init(g, cfg, seed);
            Rng wr(seed ^ 0x99998888ULL);
            uint64_t ss = seed * 1000ULL;
            docs.idx0 = docs.idx1 = docs.idx2 = 0;
            std::cout << "=== S3 DIAG Port " << port << " ===\n";
            for (int ep = 0; ep < 12; ++ep) {
                float nov = run_s3_episode(g, st, cfg, pool, port, docs, wr, ss);
                std::cout << "  ep=" << std::setw(2) << ep << " nov=" << std::fixed << std::setprecision(5) << nov << "\n";
            }
        }
        return 0;
    }

    auto t0 = std::chrono::steady_clock::now();
    const std::array<uint64_t, 4> seeds = {4001ULL, 4002ULL, 4003ULL, 4004ULL};
    PortDynConfig pc_lp;
    PortDynConfig pc_nov; pc_nov.name = "nu_nov_only"; pc_nov.use_lp = false; pc_nov.g_nov = 1.60f; pc_nov.hab_gain = 0.04f;

    std::array<double, 4> lp_l{0,0,0,0}, lp_p{0,0,0,0}, nov_l{0,0,0,0}, nov_p{0,0,0,0}, rnd_l{0,0,0,0}, rnd_p{0,0,0,0};
    std::array<double, 4> fr_in{0,0,0,0}, fr_fr{0,0,0,0}, m_std{0,0,0,0}, m_swp{0,0,0,0};

    for (uint64_t seed : seeds) {
        auto g = build_so02_graph(16384, 1, seed);
        RandomProj4x64 proj; proj.init(seed ^ 0x533033ULL);
        DocStreams base_docs;
        for (auto& v : c_vis) base_docs.p0_seq.push_back(proj.project(v));
        for (auto& v : c_rm)  base_docs.p1_seq.push_back(proj.project(v));
        for (auto& v : c_th)  base_docs.p2_seq.push_back(proj.project(v));

        // Main: LP_Hab, nu_nov_only, UniformRandom (40ep after 20ep VISION.md familiarization)
        for (int arm = 0; arm < 3; ++arm) {
            So04State st; st.init(g, cfg, seed);
            PortDynState ps;
            DocStreams docs = base_docs;
            Rng ar(seed ^ 0x11112222ULL), wr(seed ^ 0x99998888ULL);
            uint64_t ss = seed * 1000ULL;
            const PortDynConfig& pc = (arm == 1) ? pc_nov : pc_lp;
            BaselinePolicy pol = (arm == 2) ? BaselinePolicy::UNIFORM_RANDOM : BaselinePolicy::EMERGENT;
            for (int e = 0; e < 20; ++e) {
                float nov = run_s3_episode(g, st, cfg, pool, 0, docs, wr, ss);
                update_port_traces_cont(ps, pc, 0, nov);
            }
            ps.fat_rest = 0.0f;
            std::array<double, 4> l{}, p{};
            run_s3_phase(g, st, cfg, pool, ps, pc, docs, pol, 40, ar, wr, ss, So02Intervention::NONE, &l, &p);
            for (int k = 0; k < 4; ++k) {
                if (arm == 0) { lp_l[k] += l[k]/4.0; lp_p[k] += p[k]/4.0; }
                else if (arm == 1) { nov_l[k] += l[k]/4.0; nov_p[k] += p[k]/4.0; }
                else { rnd_l[k] += l[k]/4.0; rnd_p[k] += p[k]/4.0; }
            }
        }

        // IV_FREEZE_PLAST
        {
            So04State st_b; st_b.init(g, cfg, seed);
            PortDynState ps_b; DocStreams d_b = base_docs;
            Rng wr_b(seed ^ 0x44445555ULL); uint64_t ss_b = seed * 2000ULL;
            for (int e = 0; e < 20; ++e) {
                float nov = run_s3_episode(g, st_b, cfg, pool, 0, d_b, wr_b, ss_b);
                update_port_traces_cont(ps_b, pc_lp, 0, nov);
            }
            ps_b.fat_rest = 0.0f;
            So04State st_in = st_b, st_fr = st_b;
            PortDynState ps_in = ps_b, ps_fr = ps_b;
            DocStreams d_in = d_b, d_fr = d_b;
            Rng ar_in(seed ^ 0xAAAA1111ULL), ar_fr(seed ^ 0xAAAA1111ULL);
            Rng wr_in = wr_b, wr_fr = wr_b; uint64_t ss_in = ss_b, ss_fr = ss_b;
            auto r_in = run_s3_phase(g, st_in, cfg, pool, ps_in, pc_lp, d_in, BaselinePolicy::EMERGENT, 25, ar_in, wr_in, ss_in, So02Intervention::NONE);
            auto r_fr = run_s3_phase(g, st_fr, cfg, pool, ps_fr, pc_lp, d_fr, BaselinePolicy::EMERGENT, 25, ar_fr, wr_fr, ss_fr, So02Intervention::FREEZE_PLASTICITY);
            for (int k = 0; k < 4; ++k) { fr_in[k] += r_in[k]/4.0; fr_fr[k] += r_fr[k]/4.0; }
        }

        // IV_SUBSTRATE_MEMORY_SWAP (all-zero PortDynState!)
        {
            So04State st0, st1; st0.init(g, cfg, seed); st1.init(g, cfg, seed);
            DocStreams d0 = base_docs, d1 = base_docs;
            Rng wr0(seed ^ 0x66667777ULL), wr1(seed ^ 0x66667777ULL);
            uint64_t ss0 = seed * 3000ULL, ss1 = seed * 3000ULL;
            for (int e = 0; e < 12; ++e) {
                run_s3_episode(g, st0, cfg, pool, 0, d0, wr0, ss0);
                run_s3_episode(g, st1, cfg, pool, 1, d1, wr1, ss1);
            }
            PortDynState ps0, ps1;
            Rng ar0(seed ^ 0xBBBB2222ULL), ar1(seed ^ 0xBBBB2222ULL);
            auto r0 = run_s3_phase(g, st0, cfg, pool, ps0, pc_lp, d0, BaselinePolicy::EMERGENT, 20, ar0, wr0, ss0);
            auto r1 = run_s3_phase(g, st1, cfg, pool, ps1, pc_lp, d1, BaselinePolicy::EMERGENT, 20, ar1, wr1, ss1);
            for (int k = 0; k < 4; ++k) { m_std[k] += r0[k]/4.0; m_swp[k] += r1[k]/4.0; }
        }
    }

    auto t1 = std::chrono::steady_clock::now();
    double wall_s = std::chrono::duration<double>(t1 - t0).count();

    std::cout << std::fixed << std::setprecision(4);
    std::cout << "\n=== S2->S3 Pilot (SO04_F12_Quiet, N=16384, seeds 4001..4004) ===\n";
    std::cout << "  LP_Hab:        L0..15[P1=" << lp_l[1] << " P2=" << lp_l[2] << "] P16..39[P2=" << lp_p[2] << " P3=" << lp_p[3] << "]\n";
    std::cout << "  nu_nov_only:   L0..15[P1=" << nov_l[1] << " P2=" << nov_l[2] << "] P16..39[P2=" << nov_p[2] << " P3=" << nov_p[3] << "]\n";
    std::cout << "  UniformRandom: L0..15[P1=" << rnd_l[1] << " P2=" << rnd_l[2] << "] P16..39[P2=" << rnd_p[2] << " P3=" << rnd_p[3] << "]\n";
    std::cout << "  INTACT:        P0=" << fr_in[0] << " P1=" << fr_in[1] << " P2=" << fr_in[2] << " P3=" << fr_in[3] << "\n";
    std::cout << "  FREEZE_PLAST:  P0=" << fr_fr[0] << " P1=" << fr_fr[1] << " P2=" << fr_fr[2] << " P3=" << fr_fr[3] << "\n";
    std::cout << "  MEM_STD(P0):   P0=" << m_std[0] << " P1=" << m_std[1] << " P2=" << m_std[2] << " P3=" << m_std[3] << "\n";
    std::cout << "  MEM_SWAP(P1):  P0=" << m_swp[0] << " P1=" << m_swp[1] << " P2=" << m_swp[2] << " P3=" << m_swp[3] << "\n";
    std::cout << "Wall time: " << wall_s << " s\n";

    std::ostringstream js;
    js << std::fixed << std::setprecision(4);
    js << "{\n  \"experiment\": \"EXP-0012 SO-05 Wave 2B S2->S3 Pilot (Real Char-Trigram D=64 Streams)\",\n"
       << "  \"law\": \"SO04_F12_Quiet\", \"N\": 16384, \"seeds\": [4001, 4002, 4003, 4004],\n"
       << "  \"lp_hab\": {\"l_p1\": " << lp_l[1] << ", \"l_p2\": " << lp_l[2] << ", \"post_p2\": " << lp_p[2] << ", \"post_p3\": " << lp_p[3] << "},\n"
       << "  \"nu_nov_only\": {\"l_p1\": " << nov_l[1] << ", \"l_p2\": " << nov_l[2] << ", \"post_p2\": " << nov_p[2] << ", \"post_p3\": " << nov_p[3] << "},\n"
       << "  \"uniform_random\": {\"l_p1\": " << rnd_l[1] << ", \"l_p2\": " << rnd_l[2] << ", \"post_p2\": " << rnd_p[2] << ", \"post_p3\": " << rnd_p[3] << "},\n"
       << "  \"iv_freeze_plast\": {\"intact_p1\": " << fr_in[1] << ", \"freeze_p1\": " << fr_fr[1] << ", \"intact_p3\": " << fr_in[3] << ", \"freeze_p3\": " << fr_fr[3] << "},\n"
       << "  \"iv_mem_swap\": {\"std_p0\": " << m_std[0] << ", \"std_p1\": " << m_std[1] << ", \"swap_p0\": " << m_swp[0] << ", \"swap_p1\": " << m_swp[1] << "},\n"
       << "  \"wall_sec\": " << wall_s << "\n}\n";
    std::ofstream ofs(out_path);
    ofs << js.str();
    ofs.close();
    return 0;
}
