// SynapticContinuum V4 — Campaign 09 Wave 16:
// Integrated Live C++ SignificanceField Multi-Scale Verification of I85 + I86 + I87
// across sizes (N=64 short vs N=160 medium vs N=240 full) on BOTH synthetic AND real llama.cpp 256D prose!
//
// Part A (I85 Integrated Retroactive Re-Interpretation):
//   - Synthetic Era-1 (v1->u1 + hidden u_retro*p1*p2, v2 invisible) -> Era-2 (v2->u2, v3->u3)
//     tested at N=64, N=160, N=240 + LINEAR_ONLY_ERA1 & PURE_NULL_ERA1 controls!
// Part B (I86 Integrated Inter-Individual Polar Grafting on REAL llama.cpp 256D Prose!):
//   - Donor A (REAL_CONJ_PROSE, mphi=1) -> graft_meta_phi_from(donor, 0.35f) into:
//     * Recipient B1 (REAL_LIN_PROSE: knows Weather & Tide linearly, ZERO conjunctive exposure!)
//     * Recipient B2 (C08_CLEAN_MULTISTORY: disjoint domain -> must REJECT!)
//     * Evaluate B1's held-out 48 unseen REAL_CONJ_PROSE error BEFORE vs AFTER zero-memory graft!
// Part C (I87 Integrated Autonomous Spectral Blind-Spot Monitor across sizes N=64, 160, 240):
//   - LOCALIZED_BLIND_SPOT (N=64, 160, 240) vs NOISY_TV (sigma=0.75) vs ISOTROPIC_NULL vs REAL PROSE!

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include "runtime/significance_field.hpp"

using namespace v4;

static bool load_bin_256(const std::string& path, std::vector<float>& out, uint32_t& n_out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    uint32_t n = 0, d = 0;
    f.read(reinterpret_cast<char*>(&n), 4);
    f.read(reinterpret_cast<char*>(&d), 4);
    if (!f || d != 256u || n == 0u) return false;
    out.resize(static_cast<size_t>(n) * 256u);
    f.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(out.size() * 4u));
    n_out = n;
    return !!f;
}

static void norm256(float* v) {
    double s = 0.0;
    for (int i = 0; i < 256; ++i) s += static_cast<double>(v[i]) * static_cast<double>(v[i]);
    const float inv = 1.0f / static_cast<float>(std::sqrt(s + 1e-12));
    for (int i = 0; i < 256; ++i) v[i] *= inv;
}

static float cos256(const float* a, const float* b) {
    double da = 0.0, db = 0.0, dab = 0.0;
    for (int i = 0; i < 256; ++i) {
        dab += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        da  += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        db  += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    return static_cast<float>(dab / (std::sqrt(da * db) + 1e-12));
}

static SignificanceConfig make_cfg() {
    SignificanceConfig scfg{};
    scfg.mode = SigLawMode::META_AUTO;
    scfg.disp_law = DispositionLaw::MULTISCALE_FULL;
    scfg.c07_recon_law = ReconLaw::EXPLANATORY;
    scfg.c08_self_dev = true;
    scfg.c09_func_geom = true;
    scfg.c09_op_sham = false;
    return scfg;
}

static void mk_orth_256(std::mt19937& rng, std::vector<std::vector<float>>& B, size_t k) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    B.assign(k, std::vector<float>(256u, 0.0f));
    for (size_t i = 0; i < k; ++i) {
        // Place orthonormal basis in the symmetric 4-fold Hadamard invariant subspace so 256->64 preserves orthogonality!
        for (size_t d = 0; d < 64u; ++d) {
            const float val = nd(rng);
            B[i][d] = B[i][d + 64u] = B[i][d + 128u] = B[i][d + 192u] = val;
        }
        for (size_t j = 0; j < i; ++j) {
            double dp = 0.0;
            for (size_t c = 0; c < 256u; ++c) dp += B[i][c] * B[j][c];
            for (size_t c = 0; c < 256u; ++c) B[i][c] -= static_cast<float>(dp) * B[j][c];
        }
        norm256(B[i].data());
    }
}

static float eval_ho_err(SignificanceField& sf, const std::vector<float>& xp,
                         const std::vector<float>& xc, uint32_t s, uint32_t e, uint64_t& mp_hits_delta) {
    auto st0 = sf.stats();
    double se = 0.0;
    for (uint32_t i = s; i < e; ++i) {
        float out_z[256]{}; float str = 0.0f, cb = 0.0f;
        bool ok = sf.query_interpretation(&xp[i * 256u], 1u, 1u, out_z, str, cb, nullptr, false, nullptr);
        if (!ok) std::memcpy(out_z, &xp[i * 256u], sizeof(out_z));
        se += 1.0 - static_cast<double>(cos256(out_z, &xc[i * 256u]));
    }
    auto st1 = sf.stats();
    mp_hits_delta = st1.c09_meta_phi_pred_hits - st0.c09_meta_phi_pred_hits;
    return static_cast<float>(se / (e - s));
}

int main() {
    std::ofstream jf("docs/campaign09_evidence/wave16_integrated_multiscale.json");
    jf << "{\n  \"experiment\": \"c09_wave16_integrated_i85_i86_i87_multiscale\",\n";

    // =========================================================================
    // PART A: LIVE I85 RETROACTIVE RE-INTERPRETATION ACROSS SIZES (N=64, 160, 240)
    // =========================================================================
    std::printf("=== PART A: LIVE I85 RETROACTIVE RE-INTERPRETATION (MULTI-SCALE N=64, 160, 240) ===\n");
    jf << "  \"part_a_i85_retro\": [\n";
    struct RetroCase { std::string name; uint32_t N; int mode; }; // mode: 0=hidden_conj, 1=linear_only, 2=pure_null
    std::vector<RetroCase> rcases = {
        {"RETRO_HIDDEN_CONJ_N64",  64,  0},
        {"RETRO_HIDDEN_CONJ_N160", 160, 0},
        {"RETRO_HIDDEN_CONJ_N240", 240, 0},
        {"RETRO_LINEAR_ONLY_N240", 240, 1},
        {"RETRO_PURE_NULL_N240",   240, 2},
    };
    for (size_t ci = 0; ci < rcases.size(); ++ci) {
        const auto& rc = rcases[ci];
        SignificanceField sf(make_cfg());
        std::mt19937 rng(85001u + static_cast<uint32_t>(ci));
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<std::vector<float>> B;
        mk_orth_256(rng, B, 7u); // B[0]=v1, B[1]=v2, B[2]=v3, B[3]=u1, B[4]=u2, B[5]=u3, B[6]=u_retro
        uint64_t t_ms = 1000ULL, seq = 1ULL;
        // Era 1: v1->u1 + hidden u_retro*(p1*p2) (v2 has ZERO linear signal in Era 1!)
        for (uint32_t i = 0; i < rc.N; ++i) {
            float zp[256]{}, zc[256]{};
            for (int d = 0; d < 256; ++d) zp[d] = nd(rng);
            norm256(zp);
            float p1 = cos256(zp, B[0].data()) * 16.0f; // scale O(1)
            float p2 = cos256(zp, B[1].data()) * 16.0f;
            for (int d = 0; d < 256; ++d) {
                if (rc.mode == 2) zc[d] = nd(rng);
                else {
                    zc[d] = zp[d] + 0.85f * p1 * B[3][d] * 0.25f + 0.12f * nd(rng);
                    if (rc.mode == 0) zc[d] += 1.25f * (p1 * p2) * B[6][d] * 0.25f;
                }
            }
            norm256(zc);
            sf.observe_transition(zp, zc, 1u, 1u, 1u, 1u, false, 0.0f, t_ms, seq++);
            t_ms += 400ULL;
        }
        for (int sw = 0; sw < 600; ++sw) { t_ms += 250ULL; (void)sf.maybe_retrograde_sweep(t_ms, seq); }
        auto st_e1 = sf.stats();

        // Era 2: v1->u1, v2->u2, v3->u3 (acquires v2, ZERO u_retro! Displaces Era 1 into c09_retro_archive!)
        for (uint32_t i = 0; i < 256u; ++i) {
            float zp[256]{}, zc[256]{};
            for (int d = 0; d < 256; ++d) zp[d] = nd(rng);
            norm256(zp);
            float p1 = cos256(zp, B[0].data()) * 16.0f;
            float p2 = cos256(zp, B[1].data()) * 16.0f;
            float p3 = cos256(zp, B[2].data()) * 16.0f;
            for (int d = 0; d < 256; ++d) {
                zc[d] = zp[d] + 0.85f * p1 * B[3][d] * 0.25f + 0.90f * p2 * B[4][d] * 0.25f
                              + 0.70f * p3 * B[5][d] * 0.25f + 0.12f * nd(rng);
            }
            norm256(zc);
            sf.observe_transition(zp, zc, 1u, 1u, 1u, 1u, false, 0.0f, t_ms, seq++);
            t_ms += 400ULL;
        }
        for (int sw = 0; sw < 600; ++sw) { t_ms += 250ULL; (void)sf.maybe_retrograde_sweep(t_ms, seq); }
        auto st_e2 = sf.stats();

        std::printf("  %-24s | E1(bops=%u,mphi=%u) -> E2(bops=%u,mphi=%u,retro_unlocks=%llu)\n",
                    rc.name.c_str(), st_e1.c09_bilin_ops, st_e1.c09_meta_phi_ops,
                    st_e2.c09_bilin_ops, st_e2.c09_meta_phi_ops,
                    static_cast<unsigned long long>(st_e2.c09_retro_unlocks));
        jf << "    {\"name\": \"" << rc.name << "\", \"N\": " << rc.N
           << ", \"e1_bops\": " << st_e1.c09_bilin_ops << ", \"e1_mphi\": " << st_e1.c09_meta_phi_ops
           << ", \"e2_bops\": " << st_e2.c09_bilin_ops << ", \"e2_mphi\": " << st_e2.c09_meta_phi_ops
           << ", \"retro_unlocks\": " << st_e2.c09_retro_unlocks << "}"
           << (ci + 1 < rcases.size() ? "," : "") << "\n";
    }
    jf << "  ],\n";

    // =========================================================================
    // PART B: LIVE I86 INTER-INDIVIDUAL POLAR GRAFTING ON REAL llama.cpp PROSE!
    // =========================================================================
    std::printf("\n=== PART B: LIVE I86 INTER-INDIVIDUAL POLAR GRAFTING ON REAL llama.cpp PROSE ===\n");
    const std::string base = "/mnt/work/v4_scratch/campaign09/real_prose_worlds";
    std::vector<float> conj_p, conj_c, lin_p, lin_c, c08_x;
    uint32_t n_conj = 0, n_lin = 0, n_c08 = 0;
    load_bin_256(base + "/conj_prev.bin", conj_p, n_conj);
    load_bin_256(base + "/conj_curr.bin", conj_c, n_conj);
    load_bin_256(base + "/lin_prev.bin",  lin_p,  n_lin);
    load_bin_256(base + "/lin_curr.bin",  lin_c,  n_lin);
    load_bin_256("/mnt/work/v4_scratch/campaign08/corpus/c08_clean_multistory_mv.bin", c08_x, n_c08);

    auto train_sf = [](SignificanceField& sf, const std::vector<float>& xp, const std::vector<float>& xc, uint32_t cnt) {
        uint64_t t_ms = 1000ULL, seq = 1ULL;
        for (uint32_t i = 0; i < cnt; ++i) {
            sf.observe_transition(&xp[i * 256u], &xc[i * 256u], 1u, 1u, 1u, 1u, false, 0.0f, t_ms, seq++);
            t_ms += 400ULL;
        }
        for (int sw = 0; sw < 600; ++sw) { t_ms += 250ULL; (void)sf.maybe_retrograde_sweep(t_ms, seq); }
    };
    // Donor A: REAL_CONJ_PROSE (first 192)
    SignificanceField donor_a(make_cfg());
    train_sf(donor_a, conj_p, conj_c, 192u);
    // Recipient B1: REAL_LIN_PROSE (first 192 — knows Weather & Tide linearly, ZERO conjunctive exposure!)
    SignificanceField recip_b1(make_cfg());
    train_sf(recip_b1, lin_p, lin_c, 192u);
    // Recipient B2: C08_CLEAN_MULTISTORY (completely disjoint prose world!)
    std::vector<float> c08_p((n_c08 - 1u) * 256u), c08_c((n_c08 - 1u) * 256u);
    for (uint32_t i = 0; i + 1u < n_c08; ++i) {
        std::memcpy(&c08_p[i * 256u], &c08_x[i * 256u], 256u * sizeof(float));
        std::memcpy(&c08_c[i * 256u], &c08_x[(i + 1u) * 256u], 256u * sizeof(float));
    }
    SignificanceField recip_b2(make_cfg());
    train_sf(recip_b2, c08_p, c08_c, n_c08 - 1u);

    uint64_t mp_b1_pre = 0, mp_b1_post = 0, mp_a = 0;
    float err_a = eval_ho_err(donor_a, conj_p, conj_c, 192u, 240u, mp_a);
    float err_b1_pre = eval_ho_err(recip_b1, conj_p, conj_c, 192u, 240u, mp_b1_pre);
    auto rep_b1 = recip_b1.graft_meta_phi_from(donor_a, 0.35f);
    float err_b1_post = eval_ho_err(recip_b1, conj_p, conj_c, 192u, 240u, mp_b1_post);
    auto rep_b2 = recip_b2.graft_meta_phi_from(donor_a, 0.35f);

    std::printf("  Donor A (REAL_CONJ_PROSE): bops=%u mphi=%u HO_Err=%.5f mpHits=%llu\n",
                donor_a.stats().c09_bilin_ops, donor_a.stats().c09_meta_phi_ops, err_a, static_cast<unsigned long long>(mp_a));
    std::printf("  Recip B1 (REAL_LIN_PROSE): accepted=%d ops=%u tau050=%.4f rsmooth=%.4f | HO_Err pre=%.5f -> post=%.5f (mpHits %llu->%llu)\n",
                rep_b1.accepted ? 1 : 0, rep_b1.ops_grafted, rep_b1.tau_grass_050, rep_b1.readiness_smooth,
                err_b1_pre, err_b1_post, static_cast<unsigned long long>(mp_b1_pre), static_cast<unsigned long long>(mp_b1_post));
    std::printf("  Recip B2 (C08_DISJOINT):   accepted=%d ops=%u tau050=%.4f rsmooth=%.4f\n",
                rep_b2.accepted ? 1 : 0, rep_b2.ops_grafted, rep_b2.tau_grass_050, rep_b2.readiness_smooth);

    jf << "  \"part_b_i86_real_prose_graft\": {\n"
       << "    \"donor_a\": {\"bops\": " << donor_a.stats().c09_bilin_ops << ", \"mphi\": " << donor_a.stats().c09_meta_phi_ops
       << ", \"ho_err\": " << err_a << ", \"mp_hits\": " << mp_a << "},\n"
       << "    \"recip_b1_lin_prose\": {\"accepted\": " << (rep_b1.accepted ? "true" : "false")
       << ", \"ops_grafted\": " << rep_b1.ops_grafted << ", \"tau_grass_050\": " << rep_b1.tau_grass_050
       << ", \"readiness_smooth\": " << rep_b1.readiness_smooth << ", \"ho_err_pre\": " << err_b1_pre
       << ", \"ho_err_post\": " << err_b1_post << ", \"mp_hits_pre\": " << mp_b1_pre
       << ", \"mp_hits_post\": " << mp_b1_post << "},\n"
       << "    \"recip_b2_c08_disjoint\": {\"accepted\": " << (rep_b2.accepted ? "true" : "false")
       << ", \"ops_grafted\": " << rep_b2.ops_grafted << ", \"tau_grass_050\": " << rep_b2.tau_grass_050
       << ", \"readiness_smooth\": " << rep_b2.readiness_smooth << "}\n  },\n";

    // =========================================================================
    // PART C: LIVE I87 AUTONOMOUS SPECTRAL BLIND-SPOT MONITOR ACROSS SIZES
    // =========================================================================
    std::printf("\n=== PART C: LIVE I87 SPECTRAL BLIND-SPOT MONITOR (MULTI-SCALE & NOISY TV) ===\n");
    jf << "  \"part_c_i87_blind_spot\": [\n";
    struct BsCase { std::string name; uint32_t N; int kind; }; // 0=localized_bs, 1=noisy_tv_bops2, 2=pure_null, 3=real_conj, 4=c08, 5=c08_shuf
    std::vector<BsCase> bcases = {
        {"BLIND_SPOT_LOC_N64",      64,  0},
        {"BLIND_SPOT_LOC_N160",     160, 0},
        {"BLIND_SPOT_LOC_N240",     240, 0},
        {"ACTIVE_NOISY_TV_BOPS2",   240, 1},
        {"PURE_NULL_N240",          240, 2},
        {"REAL_CONJ_PROSE_N240",    240, 3},
        {"C08_CLEAN_N164",          164, 4},
        {"C08_SHUFFLED_N164",       164, 5},
    };
    for (size_t bi = 0; bi < bcases.size(); ++bi) {
        const auto& bc = bcases[bi];
        SignificanceField sf(make_cfg());
        uint64_t t_ms = 1000ULL, seq = 1ULL;
        if (bc.kind == 3) {
            for (uint32_t i = 0; i < n_conj; ++i) {
                sf.observe_transition(&conj_p[i * 256u], &conj_c[i * 256u], 1u, 1u, 1u, 1u, false, 0.0f, t_ms, seq++);
                t_ms += 400ULL;
            }
        } else if (bc.kind == 4 || bc.kind == 5) {
            std::vector<uint32_t> perm(n_c08 - 1u);
            for (uint32_t i = 0; i + 1u < n_c08; ++i) perm[i] = i + 1u;
            if (bc.kind == 5) {
                std::mt19937 srng(12345u);
                for (size_t i = perm.size() - 1u; i > 0u; --i) std::swap(perm[i], perm[srng() % (i + 1u)]);
            }
            for (uint32_t i = 0; i + 1u < n_c08; ++i) {
                sf.observe_transition(&c08_x[i * 256u], &c08_x[perm[i] * 256u], 1u, 1u, 1u, 1u, false, 0.0f, t_ms, seq++);
                t_ms += 400ULL;
            }
        } else {
            std::mt19937 rng(87001u + static_cast<uint32_t>(bi));
            std::normal_distribution<float> nd(0.0f, 1.0f);
            std::vector<std::vector<float>> B;
            mk_orth_256(rng, B, 7u);
            for (uint32_t i = 0; i < bc.N; ++i) {
                float zp[256]{}, zc[256]{};
                for (int d = 0; d < 256; ++d) zp[d] = nd(rng);
                norm256(zp);
                float p1 = cos256(zp, B[0].data()) * 16.0f;
                float p2 = cos256(zp, B[1].data()) * 16.0f;
                float p3 = cos256(zp, B[2].data()) * 16.0f;
                float p4 = cos256(zp, B[3].data()) * 16.0f;
                float p5 = cos256(zp, B[4].data()) * 16.0f;
                for (int d = 0; d < 256; ++d) {
                    if (bc.kind == 2) zc[d] = nd(rng);
                    else if (bc.kind == 1) zc[d] = zp[d] + 1.30f * p1 * B[5][d] * 0.25f + 1.25f * p2 * B[6][d] * 0.25f + 0.45f * nd(rng);
                    else {
                        float bs_term = (p3 > 0.0f) ? (((p4 > 0.0f) == (p5 > 0.0f) ? 1.0f : -1.0f) * 1.4f) : 0.0f;
                        zc[d] = zp[d] + 0.85f * p1 * B[5][d] * 0.25f + 0.80f * p2 * B[6][d] * 0.25f
                                      + bs_term * B[4][d] * 0.25f + 0.12f * nd(rng);
                    }
                }
                norm256(zc);
                sf.observe_transition(zp, zc, 1u, 1u, 1u, 1u, false, 0.0f, t_ms, seq++);
                t_ms += 400ULL;
            }
        }
        for (int sw = 0; sw < 600; ++sw) { t_ms += 250ULL; (void)sf.maybe_retrograde_sweep(t_ms, seq); }
        auto st = sf.stats();
        std::printf("  %-24s | N=%3u | bops=%u mphi=%u | blind_spot_active=%u score=%.3f\n",
                    bc.name.c_str(), bc.N, st.c09_bilin_ops, st.c09_meta_phi_ops,
                    st.c09_blind_spot_active, st.c09_blind_spot_score);
        jf << "    {\"name\": \"" << bc.name << "\", \"N\": " << bc.N
           << ", \"bops\": " << st.c09_bilin_ops << ", \"mphi\": " << st.c09_meta_phi_ops
           << ", \"blind_spot_active\": " << st.c09_blind_spot_active
           << ", \"blind_spot_score\": " << st.c09_blind_spot_score << "}"
           << (bi + 1 < bcases.size() ? "," : "") << "\n";
    }
    jf << "  ]\n}\n";
    return 0;
}
