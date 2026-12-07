#include "so03_pool.hpp"
#include "so01_medium.hpp"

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
// EXP-0012 SO-05 Wave 2B Follow-Up — S3 Pilot v2 (Bypassing 4-Channel S_A)
// Projects D=64 real character-trigram streams from:
//   Port 0 (Familiar):   VISION.md consecutive chunks
//   Port 1 (Learnable):  ROADMAP.md consecutive chunks
//   Port 2 (Noisy-TV):   THEORY.md transition-shuffled chunks
// directly into a distributed Pool_A (N_pa = 8192, k_rec = 128) via fixed
// random sparse sensory projection (k_in = 8 features/node).
// ============================================================================

constexpr int FEAT_DIM = 64;
constexpr uint32_t N_PA = 8192;
constexpr uint32_t K_REC = 128;
constexpr int K_SENS = 8;

inline std::vector<std::array<float, FEAT_DIM>> extract_doc_chunks(const std::string& path, size_t chunk_chars = 120) {
    std::ifstream ifs(path);
    if (!ifs) return {};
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

struct DistPoolGraph {
    std::vector<uint32_t> rec_src; // N_PA * K_REC
    std::vector<uint8_t>  sens_idx; // N_PA * K_SENS
    std::vector<float>    sens_sgn; // N_PA * K_SENS

    void init(uint64_t seed) {
        Rng r(seed);
        rec_src.resize(N_PA * K_REC);
        for (uint32_t i = 0; i < N_PA; ++i) {
            for (uint32_t k = 0; k < K_REC; ++k) {
                uint32_t j = r.next_u32() % N_PA;
                if (j == i) j = (j + 1) % N_PA;
                rec_src[i * K_REC + k] = j;
            }
        }
        sens_idx.resize(N_PA * K_SENS);
        sens_sgn.resize(N_PA * K_SENS);
        for (uint32_t i = 0; i < N_PA; ++i) {
            for (int k = 0; k < K_SENS; ++k) {
                sens_idx[i * K_SENS + k] = static_cast<uint8_t>(r.next_u32() % FEAT_DIM);
                sens_sgn[i * K_SENS + k] = (r.next_u32() & 1u) ? 1.0f : -1.0f;
            }
        }
    }
};

struct DistPoolState {
    std::vector<float> u, u_n;
    std::vector<float> q, q_n;
    std::vector<float> x_stp, x_stp_n;
    std::vector<float> e_fast, e_fast_n;
    std::vector<float> nu, nu_n;
    std::vector<float> w_rec;

    void init() {
        u.assign(N_PA, 0.0f);      u_n.assign(N_PA, 0.0f);
        q.assign(N_PA, 0.0f);      q_n.assign(N_PA, 0.0f);
        x_stp.assign(N_PA, 1.0f);  x_stp_n.assign(N_PA, 1.0f);
        e_fast.assign(N_PA, 0.0f); e_fast_n.assign(N_PA, 0.0f);
        nu.assign(N_PA, 0.0f);     nu_n.assign(N_PA, 0.0f);
        w_rec.assign(N_PA * K_REC, 0.002f);
    }
};

inline float step_dist_pool(const DistPoolGraph& g, DistPoolState& st, PersistentPool& pool,
                            const std::array<float, FEAT_DIM>* sens_vec, bool freeze_plast) {
    float sum_u = 0.0f;
    for (uint32_t i = 0; i < N_PA; ++i) sum_u += st.u[i];
    float mean_u = sum_u / N_PA;

    std::atomic<uint64_t> nu_q{0};
    pool.parallel_for(N_PA, [&](uint32_t lo, uint32_t hi, uint32_t) {
        double l_nu = 0.0;
        for (uint32_t i = lo; i < hi; ++i) {
            float sens_in = 0.0f;
            if (sens_vec != nullptr) {
                float dot = 0.0f;
                const uint8_t* idx = &g.sens_idx[i * K_SENS];
                const float* sgn = &g.sens_sgn[i * K_SENS];
                for (int k = 0; k < K_SENS; ++k) {
                    dot += sgn[k] * (*sens_vec)[idx[k]];
                }
                sens_in = std::max(0.0f, dot - 0.18f) * 2.8f;
            }

            float pred_drive = 0.0f;
            float rec_a = 0.0f;
            const uint32_t* src = &g.rec_src[i * K_REC];
            const float* w = &st.w_rec[i * K_REC];
            for (uint32_t k = 0; k < K_REC; ++k) {
                uint32_t j = src[k];
                pred_drive += w[k] * st.e_fast[j];
                rec_a += w[k] * st.x_stp[j] * st.u[j];
            }

            float delta_nu = std::max(0.0f, sens_in - 1.10f * pred_drive);
            float nu_next = std::clamp(0.88f * st.nu[i] + 0.18f * delta_nu, 0.0f, 1.0f);
            l_nu += nu_next;

            float drive = sens_in + 0.45f * rec_a + 0.55f * pred_drive - 1.8f * mean_u - 0.70f * st.q[i];
            float fire = (drive > 0.14f) ? std::tanh(2.5f * (drive - 0.14f)) : 0.0f;
            float un = std::clamp(0.72f * st.u[i] + 0.28f * fire, 0.0f, 1.0f);
            float qn = std::clamp(0.96f * st.q[i] + 0.06f * std::max(0.0f, un - 0.12f), 0.0f, 1.0f);
            float xn = std::clamp(st.x_stp[i] + 0.02f * (1.0f - st.x_stp[i]) - 0.12f * un * st.x_stp[i], 0.05f, 1.0f);
            float efn = std::clamp(0.94f * st.e_fast[i] + 0.18f * std::max(0.0f, un - 0.18f), 0.0f, 1.0f);

            st.u_n[i] = un;
            st.q_n[i] = qn;
            st.x_stp_n[i] = xn;
            st.e_fast_n[i] = efn;
            st.nu_n[i] = nu_next;

            if (!freeze_plast) {
                float post_exc = std::max(0.0f, un - 0.20f);
                float* wm = &st.w_rec[i * K_REC];
                float w_sum = 0.0f;
                for (uint32_t k = 0; k < K_REC; ++k) {
                    uint32_t j = src[k];
                    float wk = wm[k];
                    float dw = -0.0002f * (wk - 0.002f);
                    if (post_exc > 0.0f && st.u[j] < 0.12f && st.e_fast[j] > 0.04f) {
                        dw += 0.18f * st.e_fast[j] * post_exc * (1.0f - wk);
                    }
                    wm[k] = std::clamp(wk + dw, 0.0f, 0.25f);
                    w_sum += wm[k];
                }
                if (w_sum > 1.80f) {
                    float sc = 1.80f / w_sum;
                    for (uint32_t k = 0; k < K_REC; ++k) wm[k] *= sc;
                }
            }
        }
        nu_q.fetch_add(static_cast<uint64_t>(l_nu * 1e4), std::memory_order_relaxed);
    });

    st.u.swap(st.u_n);
    st.q.swap(st.q_n);
    st.x_stp.swap(st.x_stp_n);
    st.e_fast.swap(st.e_fast_n);
    st.nu.swap(st.nu_n);
    return static_cast<float>(static_cast<double>(nu_q.load(std::memory_order_relaxed)) * 1e-4 / N_PA);
}

struct PortDynConfig {
    std::string name = "LP_Hab";
    bool use_lp = true;
    float alpha_fast = 0.55f, alpha_slow = 0.06f, lp_deadzone = 0.001f;
    float hab_gain = 0.22f, hab_cap = 0.65f, hab_lp_supp = 160.0f, hab_decay_idle = 0.004f, dishab_gain = 10.0f;
    float fat_gain = 0.025f, fat_recov = 0.12f;
    float I_base = 0.26f, g_lp = 60.0f, g_nov = 0.20f, g_hab = 0.48f, g_fat = 0.25f, g_lat = 0.65f;
    float noise_amp = 0.022f, th_act = 0.19f;
};

struct PortDynState {
    std::array<float, 3> P{0,0,0}, exp_fast{0,0,0}, sum_fast{0,0,0}, exp_slow{0,0,0}, sum_slow{0,0,0};
    std::array<float, 3> pe_fast{0,0,0}, pe_slow{0,0,0}, lp{0,0,0}, hab{0,0,0};
    float fat_rest = 0.0f;
};

inline int select_port_continuous(PortDynState& ps, const PortDynConfig& pc, Rng& rng) {
    for (int p = 0; p < 3; ++p) ps.P[p] *= 0.35f;
    for (int t = 0; t < 24; ++t) {
        std::array<float, 3> Pn{};
        for (int p = 0; p < 3; ++p) {
            float lat = 0.0f;
            for (int q = 0; q < 3; ++q) if (q != p) lat += std::max(0.0f, ps.P[q]);
            float drive = pc.I_base + (pc.use_lp ? pc.g_lp * ps.lp[p] : 0.0f) + pc.g_nov * ps.pe_fast[p]
                        - pc.g_hab * ps.hab[p] - pc.g_fat * ps.fat_rest - pc.g_lat * lat
                        + rng.uniform_f(-pc.noise_amp, pc.noise_amp);
            float fire = (drive > 0.0f) ? std::tanh(2.2f * drive) : 0.0f;
            Pn[p] = std::clamp(0.70f * ps.P[p] + 0.30f * fire, 0.0f, 1.0f);
        }
        ps.P = Pn;
    }
    int best = -1; float best_v = pc.th_act;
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

        float up_surprise = lp_gate * std::max(0.0f, ps.pe_fast[port] - ps.pe_slow[port] - 0.010f);
        if (up_surprise > 0.0f) ps.hab[port] = std::max(0.0f, ps.hab[port] * (1.0f - std::min(0.85f, pc.dishab_gain * up_surprise)));
        float suppress = std::min(1.0f, pc.hab_lp_supp * ps.lp[port] + 45.0f * up_surprise);
        ps.hab[port] = std::clamp(ps.hab[port] + hab_gate * pc.hab_gain * std::max(0.0f, 1.0f - suppress), 0.0f, pc.hab_cap);
        for (int q = 0; q < 3; ++q) if (q != port) ps.hab[q] = std::max(0.0f, ps.hab[q] - pc.hab_decay_idle);
        ps.fat_rest = std::min(1.0f, ps.fat_rest + pc.fat_gain);
    } else {
        ps.fat_rest = std::max(0.0f, ps.fat_rest - pc.fat_recov);
        for (int q = 0; q < 3; ++q) ps.hab[q] = std::max(0.0f, ps.hab[q] - 1.5f * pc.hab_decay_idle);
    }
}

struct DocChunks {
    std::vector<std::array<float, FEAT_DIM>> p0, p1, p2;
    size_t idx0 = 0, idx1 = 0;
};

inline float run_dist_episode(const DistPoolGraph& g, DistPoolState& st, PersistentPool& pool,
                              int port, DocChunks& docs, Rng& wr, bool freeze_plast) {
    const std::array<float, FEAT_DIM>* vx = nullptr;
    const std::array<float, FEAT_DIM>* vy = nullptr;
    if (port == 0 && docs.p0.size() >= 2) {
        size_t i = docs.idx0 % (docs.p0.size() - 1);
        vx = &docs.p0[i]; vy = &docs.p0[i + 1]; docs.idx0++;
    } else if (port == 1 && docs.p1.size() >= 2) {
        size_t i = docs.idx1 % (docs.p1.size() - 1);
        vx = &docs.p1[i]; vy = &docs.p1[i + 1]; docs.idx1++;
    } else if (port == 2 && docs.p2.size() >= 2) {
        vx = &docs.p2[wr.next_u32() % docs.p2.size()];
        vy = &docs.p2[wr.next_u32() % docs.p2.size()];
    }

    double nov_sum = 0.0;
    int nov_cnt = 0;
    for (int t = 0; t < 56; ++t) {
        const std::array<float, FEAT_DIM>* sv = nullptr;
        if (port != 3) {
            if (t >= 0 && t < 10) sv = vx;
            else if (t >= 20 && t < 30) sv = vy;
        }
        float nu = step_dist_pool(g, st, pool, sv, freeze_plast);
        if (t >= 22 && t <= 35) { nov_sum += nu; ++nov_cnt; }
    }
    return (nov_cnt > 0) ? static_cast<float>(nov_sum / nov_cnt) : 0.0f;
}

enum class BaselinePolicy { EMERGENT, UNIFORM_RANDOM };

inline std::array<double, 4> run_phase(const DistPoolGraph& g, DistPoolState& st, PersistentPool& pool,
                                       PortDynState& ps, const PortDynConfig& pc, DocChunks& docs,
                                       BaselinePolicy pol, int num_ep, Rng& ar, Rng& wr, bool freeze_plast,
                                       std::array<double, 4>* l0_15 = nullptr, std::array<double, 4>* p16_39 = nullptr) {
    std::array<double, 4> cnt{0,0,0,0};
    if (l0_15) *l0_15 = {0,0,0,0};
    if (p16_39) *p16_39 = {0,0,0,0};
    for (int ep = 0; ep < num_ep; ++ep) {
        int port = (pol == BaselinePolicy::EMERGENT) ? select_port_continuous(ps, pc, ar) : static_cast<int>(ar.next_u32() % 4);
        float nov = run_dist_episode(g, st, pool, port, docs, wr, freeze_plast);
        update_port_traces_cont(ps, pc, port, nov);
        cnt[port] += 1.0 / num_ep;
        if (l0_15 && ep < 16) (*l0_15)[port] += 1.0 / 16.0;
        if (p16_39 && ep >= 16) (*p16_39)[port] += 1.0 / std::max(1, num_ep - 16);
    }
    return cnt;
}

} // namespace

int main(int argc, char** argv) {
    std::string out_path = "runs/so05_disc/s3_pilot_v2_results.json";
    bool diag = false;
    for (int a = 1; a < argc; ++a) {
        if (std::string(argv[a]) == "--out" && a + 1 < argc) out_path = argv[++a];
        else if (std::string(argv[a]) == "--diag") diag = true;
    }
    std::filesystem::create_directories(std::filesystem::path(out_path).parent_path());

    DocChunks base_docs;
    base_docs.p0 = extract_doc_chunks("../../VISION.md", 120);
    base_docs.p1 = extract_doc_chunks("../../ROADMAP.md", 120);
    base_docs.p2 = extract_doc_chunks("../../THEORY.md", 120);
    PersistentPool pool(12, true);

    if (diag) {
        DistPoolGraph g; g.init(4001ULL);
        for (int port = 0; port < 3; ++port) {
            DistPoolState st; st.init();
            DocChunks d = base_docs; Rng wr(4001ULL ^ 0x99998888ULL);
            std::cout << "=== S3_V2 DIAG Port " << port << " ===\n";
            for (int ep = 0; ep < 12; ++ep) {
                float nov = run_dist_episode(g, st, pool, port, d, wr, false);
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
        DistPoolGraph g; g.init(seed);
        for (int arm = 0; arm < 3; ++arm) {
            DistPoolState st; st.init(); PortDynState ps; DocChunks d = base_docs;
            Rng ar(seed ^ 0x11112222ULL), wr(seed ^ 0x99998888ULL);
            const PortDynConfig& pc = (arm == 1) ? pc_nov : pc_lp;
            BaselinePolicy pol = (arm == 2) ? BaselinePolicy::UNIFORM_RANDOM : BaselinePolicy::EMERGENT;
            for (int e = 0; e < 20; ++e) {
                float nov = run_dist_episode(g, st, pool, 0, d, wr, false);
                update_port_traces_cont(ps, pc, 0, nov);
            }
            ps.fat_rest = 0.0f;
            std::array<double, 4> l{}, p{};
            run_phase(g, st, pool, ps, pc, d, pol, 40, ar, wr, false, &l, &p);
            for (int k = 0; k < 4; ++k) {
                if (arm == 0) { lp_l[k] += l[k]/4.0; lp_p[k] += p[k]/4.0; }
                else if (arm == 1) { nov_l[k] += l[k]/4.0; nov_p[k] += p[k]/4.0; }
                else { rnd_l[k] += l[k]/4.0; rnd_p[k] += p[k]/4.0; }
            }
        }
        {
            DistPoolState st_b; st_b.init(); PortDynState ps_b; DocChunks d_b = base_docs;
            Rng wr_b(seed ^ 0x44445555ULL);
            for (int e = 0; e < 20; ++e) {
                float nov = run_dist_episode(g, st_b, pool, 0, d_b, wr_b, false);
                update_port_traces_cont(ps_b, pc_lp, 0, nov);
            }
            ps_b.fat_rest = 0.0f;
            DistPoolState st_in = st_b, st_fr = st_b;
            PortDynState ps_in = ps_b, ps_fr = ps_b;
            DocChunks d_in = d_b, d_fr = d_b;
            Rng ar_in(seed ^ 0xAAAA1111ULL), ar_fr(seed ^ 0xAAAA1111ULL);
            Rng wr_in = wr_b, wr_fr = wr_b;
            auto r_in = run_phase(g, st_in, pool, ps_in, pc_lp, d_in, BaselinePolicy::EMERGENT, 25, ar_in, wr_in, false);
            auto r_fr = run_phase(g, st_fr, pool, ps_fr, pc_lp, d_fr, BaselinePolicy::EMERGENT, 25, ar_fr, wr_fr, true);
            for (int k = 0; k < 4; ++k) { fr_in[k] += r_in[k]/4.0; fr_fr[k] += r_fr[k]/4.0; }
        }
        {
            DistPoolState st0, st1; st0.init(); st1.init();
            DocChunks d0 = base_docs, d1 = base_docs;
            Rng wr0(seed ^ 0x66667777ULL), wr1(seed ^ 0x66667777ULL);
            for (int e = 0; e < 12; ++e) {
                run_dist_episode(g, st0, pool, 0, d0, wr0, false);
                run_dist_episode(g, st1, pool, 1, d1, wr1, false);
            }
            PortDynState ps0, ps1;
            Rng ar0(seed ^ 0xBBBB2222ULL), ar1(seed ^ 0xBBBB2222ULL);
            auto r0 = run_phase(g, st0, pool, ps0, pc_lp, d0, BaselinePolicy::EMERGENT, 20, ar0, wr0, false);
            auto r1 = run_phase(g, st1, pool, ps1, pc_lp, d1, BaselinePolicy::EMERGENT, 20, ar1, wr1, false);
            for (int k = 0; k < 4; ++k) { m_std[k] += r0[k]/4.0; m_swp[k] += r1[k]/4.0; }
        }
    }

    auto t1 = std::chrono::steady_clock::now();
    double wall_s = std::chrono::duration<double>(t1 - t0).count();

    std::cout << std::fixed << std::setprecision(4);
    std::cout << "\n=== S2->S3 Pilot v2 (Distributed Pool_A N=8192, seeds 4001..4004) ===\n";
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
    js << "{\n  \"experiment\": \"EXP-0012 SO-05 Wave 2B S3 Pilot v2 (Distributed Pool_A N=8192)\",\n"
       << "  \"N_pa\": " << N_PA << ", \"seeds\": [4001, 4002, 4003, 4004],\n"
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
