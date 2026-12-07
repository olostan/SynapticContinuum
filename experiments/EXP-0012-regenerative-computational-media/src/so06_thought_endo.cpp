#include "so06_thought_endo.hpp"

#include <chrono>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

#ifndef GIT_SHA
#define GIT_SHA "unknown"
#endif

int main(int argc, char** argv) {
    using namespace exp0012;
    auto t0 = std::chrono::steady_clock::now();

    EndoThoughtConfig cfg;
    uint32_t t_idle = 1800;
    uint64_t seed_start = 6001;
    uint32_t n_seeds = 4;
    uint32_t n_threads = 4;
    std::string out_path = "/tmp/so06_thought/endo_16k.json";
    std::string cli_args;

    for (int i = 0; i < argc; ++i) {
        if (i > 0) cli_args += " ";
        cli_args += argv[i];
        std::string a = argv[i];
        if (a == "--nonadj-perm") cfg.nonadj_perm = true;
        else if (a == "--t-idle" && i + 1 < argc) t_idle = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (a == "--seed-start" && i + 1 < argc) seed_start = std::stoull(argv[++i]);
        else if (a == "--n-seeds" && i + 1 < argc) n_seeds = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (a == "--threads" && i + 1 < argc) n_threads = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (a == "--N" && i + 1 < argc) {
            uint32_t n = static_cast<uint32_t>(std::stoul(argv[++i]));
            if (n == 4096) { cfg.n_sa = 1024; cfg.w_pa = 64; cfg.h_pa = 32; cfg.n_pa = 2048; }
            else if (n == 16384) { cfg.n_sa = 2048; cfg.w_pa = 128; cfg.h_pa = 64; cfg.n_pa = 8192; }
            else if (n == 65536) { cfg.n_sa = 4096; cfg.w_pa = 256; cfg.h_pa = 128; cfg.n_pa = 32768; }
        }
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
    }

    PersistentPool pool(n_threads);
    const std::array<std::pair<int, int>, 6> premises = {{
        {0, 1}, {3, 5}, {6, 7}, {1, 2}, {4, 5}, {6, 8}
    }};

    std::ofstream jf(out_path);
    jf << "{\n  \"git_sha\": \"" << GIT_SHA << "\",\n  \"cli_args\": \"" << cli_args
       << "\",\n  \"nonadj_perm\": " << (cfg.nonadj_perm ? "true" : "false")
       << ",\n  \"t_idle\": " << t_idle << ",\n  \"results\": [\n";
    bool first = true;

    std::printf("=== SO-06 Endo2Comp (%s, N_pa=%u, tidle=%u, seeds=%llu..%llu) ===\n",
                cfg.nonadj_perm ? "UNSEEN_PERM" : "ADJ", cfg.n_pa, t_idle,
                (unsigned long long)seed_start, (unsigned long long)(seed_start + n_seeds - 1));

    for (uint32_t si = 0; si < n_seeds; ++si) {
        uint64_t s = seed_start + si;
        EndoThoughtState st;
        st.init(cfg, s);
        for (int ep = 0; ep < 6; ++ep) {
            for (const auto& pr : premises) {
                for (uint32_t t = 0; t < 12; ++t) st.step(pool, pr.first, 1.0f);
                for (uint32_t t = 0; t < 4; ++t)  st.step(pool, -1, 0.0f);
                for (uint32_t t = 0; t < 12; ++t) st.step(pool, pr.second, 1.0f);
                for (uint32_t t = 0; t < 300; ++t) st.step(pool, -1, 0.0f, EndoThoughtIntervention::ELAPSED_PASSIVE, false);
            }
        }
        auto r_no  = eval_endo_thought_arm(st, pool, "NO_IDLE",         0,      EndoThoughtIntervention::NONE, false);
        auto r_pas = eval_endo_thought_arm(st, pool, "ELAPSED_PASSIVE", t_idle, EndoThoughtIntervention::ELAPSED_PASSIVE, false);
        auto r_shm = eval_endo_thought_arm(st, pool, "SHAM_IDLE",       t_idle, EndoThoughtIntervention::SHAM_IDLE, true);
        auto r_int = eval_endo_thought_arm(st, pool, "INTACT_IDLE",     t_idle, EndoThoughtIntervention::NONE, true);
        double dr = (r_int.idle_mean_pa > 1e-9) ? (r_shm.idle_mean_pa / r_int.idle_mean_pa) : 0.0;
        std::printf("seed=%llu dr=%.3f\n", (unsigned long long)s, dr);
        for (const auto& r : {r_no, r_pas, r_shm, r_int}) {
            std::printf("  %-15s | 1hop=%.4f trans=%.4f early=%.4f | cutB=%.4f lesAC=%.4f nt=%.4f | wAB=%.4f wBC=%.4f wAC=%.4f wF=%.4f | b=%d(ABC=%d) wta=%.2f pa=%.4f sw=%llu fin=%d\n",
                        r.arm.c_str(), r.one_hop, r.trans_intact, r.early_trans_intact,
                        r.trans_cut_b, r.trans_cut_b_lesion_ac, r.nontrans_margin_cut_b,
                        r.w_ab, r.w_bc, r.w_ac, r.w_foil,
                        r.n_bursts, r.n_abc, r.wta_sparsity, r.idle_mean_pa, (unsigned long long)r.idle_sw, r.finite_ok ? 1 : 0);
            if (!first) jf << ",\n";
            first = false;
            jf << "    {\"seed\":" << s << ",\"arm\":\"" << r.arm << "\""
               << ",\"one_hop\":" << r.one_hop << ",\"trans_intact\":" << r.trans_intact
               << ",\"early_trans_intact\":" << r.early_trans_intact
               << ",\"trans_cut_b\":" << r.trans_cut_b << ",\"trans_cut_b_lesion_ac\":" << r.trans_cut_b_lesion_ac
               << ",\"nontrans_margin_cut_b\":" << r.nontrans_margin_cut_b
               << ",\"w_ab\":" << r.w_ab << ",\"w_bc\":" << r.w_bc << ",\"w_ac\":" << r.w_ac
               << ",\"w_ca\":" << r.w_ca << ",\"w_foil\":" << r.w_foil
               << ",\"n_bursts\":" << r.n_bursts << ",\"n_abc\":" << r.n_abc
               << ",\"wta_sparsity\":" << r.wta_sparsity << ",\"idle_mean_pa\":" << r.idle_mean_pa
               << ",\"idle_sw\":" << r.idle_sw << ",\"finite_audit\":" << (r.finite_ok ? "true" : "false") << "}";
        }
    }
    auto t1 = std::chrono::steady_clock::now();
    double sec = std::chrono::duration<double>(t1 - t0).count();
    jf << "\n  ],\n  \"elapsed_sec\": " << sec << "\n}\n";
    jf.close();
    std::printf("Done in %.2f s -> %s\n", sec, out_path.c_str());
    return 0;
}
