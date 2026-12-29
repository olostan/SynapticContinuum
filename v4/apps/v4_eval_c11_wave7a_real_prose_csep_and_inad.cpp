// SynapticContinuum V4 — Campaign 11 Wave 7A:
// Live V4SF v17 Second-Order Inquiry Geometry (c_sep Alignment) & Unresolvable Inadequacy (origin=3)
// on REAL Qwen3-Embedding-0.6B 256D Prose!
//
// Directly resolves the two open questions exposed by Wave 6E Part A:
//   Q1: When V4SF v17 resolves REAL_CONJ_PROSE internally (refl_bif=1, refl_inad=0), it lawfully
//       earns quiet (wants_to_inquire=false). Does its acquired internal c_sep (lifted to 256D)
//       actually align with the missing Weather/Tide disambiguating direction on 48 unseen contrast
//       pairs, beating V17_SURGICAL_ABLATED, V17_LIN_HISTORY, RAW_OBS_ECHO, and RANDOM_UNIT?
//   Q2: When V4SF v17 experiences an UNRESOLVABLE real-prose contradiction (Era 1 conj_curr vs
//       Era 2 lin_curr on IDENTICAL conj_prev scenes, zero distinguishing cue!), does live V4SF v17
//       detect epistemic inadequacy (c11_refl_inadequacy >= 1) and emit origin=3 native inquiries?

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "../runtime/significance_field.hpp"

using namespace v4;

namespace {

constexpr uint32_t D = 256u;

bool load_bin_256(const std::string& path, std::vector<float>& out, uint32_t& n_out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    uint32_t n = 0, d = 0;
    f.read(reinterpret_cast<char*>(&n), 4);
    f.read(reinterpret_cast<char*>(&d), 4);
    if (!f || d != D || n == 0u) return false;
    out.resize(static_cast<size_t>(n) * D);
    f.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(out.size() * 4u));
    n_out = n;
    return !!f;
}

float dot_d(const float* a, const float* b) {
    double s = 0.0;
    for (uint32_t i = 0; i < D; ++i) s += static_cast<double>(a[i]) * b[i];
    return static_cast<float>(s);
}
float norm_d(const float* a) { return std::sqrt(std::max(0.0f, dot_d(a, a))); }
void unit_d(float* a) {
    float n = norm_d(a);
    if (n > 1e-9f) { float inv = 1.0f / n; for (uint32_t i = 0; i < D; ++i) a[i] *= inv; }
}
float cos_d(const float* a, const float* b) {
    float na = norm_d(a), nb = norm_d(b);
    return (na > 1e-9f && nb > 1e-9f) ? (dot_d(a, b) / (na * nb)) : 0.0f;
}

SignificanceConfig make_cfg() {
    SignificanceConfig cfg{};
    cfg.mode = SigLawMode::META_AUTO;
    cfg.disp_law = DispositionLaw::MULTISCALE_FULL;
    cfg.c07_recon_law = ReconLaw::EXPLANATORY;
    cfg.c08_self_dev = true;
    cfg.c09_func_geom = true;
    cfg.c10_learned_epist_disp = true;
    cfg.c11_reflective = true;
    return cfg;
}

} // namespace

int main(int argc, char** argv) {
    std::string out_json = (argc > 1) ? argv[1] : "docs/campaign11_evidence/wave7a_real_prose_csep_and_inad.json";
    const std::string pdir = "/mnt/work/v4_scratch/campaign09/real_prose_worlds/";
    std::vector<float> cp, cc, lp, lc;
    uint32_t n1 = 0, n2 = 0, n3 = 0, n4 = 0;
    if (!load_bin_256(pdir + "conj_prev.bin", cp, n1) || !load_bin_256(pdir + "conj_curr.bin", cc, n2) ||
        !load_bin_256(pdir + "lin_prev.bin", lp, n3) || !load_bin_256(pdir + "lin_curr.bin", lc, n4)) {
        std::cerr << "Missing prose binaries\n";
        return 1;
    }

    // --- Q1: Resolved REAL_CONJ_PROSE -> c_sep 256D alignment with unseen disambiguating factor ---
    SignificanceField sf_conj(make_cfg()), sf_lin(make_cfg());
    uint64_t tm = 1000ULL, seq = 1ULL;
    for (uint32_t i = 0; i < 192u; ++i) {
        sf_conj.observe_transition(&cp[i * D], &cc[i * D], 1u, 1u, 1u, 1u, false, 0.0f, tm, seq);
        sf_lin.observe_transition(&lp[i * D], &lc[i * D], 1u, 1u, 1u, 1u, false, 0.0f, tm, seq);
        tm += 400ULL; seq++;
    }
    tm += 6000ULL;
    for (int sw = 0; sw < 400; ++sw) {
        tm += 250ULL;
        (void)sf_conj.maybe_retrograde_sweep(tm, seq);
        (void)sf_lin.maybe_retrograde_sweep(tm, seq);
    }

    std::vector<uint8_t> blob;
    sf_conj.serialize(blob);
    SignificanceField sf_abl(make_cfg());
    sf_abl.deserialize(blob.data(), blob.size());
    sf_abl.ablate_reflective_interference(1u, 1u);

    float csep_conj[D]{}, csep_abl[D]{}, csep_lin[D]{};
    bool has_conj = sf_conj.get_reflective_c_sep_256(1u, 1u, csep_conj);
    bool has_abl  = sf_abl.get_reflective_c_sep_256(1u, 1u, csep_abl);
    bool has_lin  = sf_lin.get_reflective_c_sep_256(1u, 1u, csep_lin);
    if (has_conj) unit_d(csep_conj);
    if (has_abl)  unit_d(csep_abl);
    if (has_lin)  unit_d(csep_lin);

    // Build 48 held-out single-factor contrast pairs from i=192..239
    std::vector<std::pair<uint32_t, uint32_t>> pairs;
    for (uint32_t i = 192u; i < 240u; ++i) {
        const float* xi = &cp[i * D]; const float* yi = &cc[i * D];
        float di[D]; for (uint32_t d = 0; d < D; ++d) di[d] = yi[d] - xi[d];
        int best_j = -1; float best_sc = -1e9f;
        for (uint32_t j = 192u; j < 240u; ++j) {
            if (i == j) continue;
            const float* xj = &cp[j * D]; const float* yj = &cc[j * D];
            float dj[D]; for (uint32_t d = 0; d < D; ++d) dj[d] = yj[d] - xj[d];
            float sc = cos_d(xi, xj) - 0.8f * cos_d(di, dj);
            if (sc > best_sc) { best_sc = sc; best_j = static_cast<int>(j); }
        }
        if (best_j >= 0) pairs.emplace_back(i, static_cast<uint32_t>(best_j));
    }

    auto eval_vec = [&](const std::string& name, bool valid, const float* q_fixed, bool use_xamb, bool use_rand) {
        std::mt19937 rng(20261228u);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        double sum_ac = 0.0;
        uint32_t hits = 0u;
        for (const auto& pr : pairs) {
            float x_amb[D], d_true[D], q[D]{};
            for (uint32_t d = 0; d < D; ++d) {
                x_amb[d] = 0.5f * (cp[pr.first * D + d] + cp[pr.second * D + d]);
                d_true[d] = cp[pr.first * D + d] - cp[pr.second * D + d];
            }
            unit_d(x_amb); unit_d(d_true);
            bool ok = valid;
            if (use_xamb) { std::memcpy(q, x_amb, sizeof(q)); ok = true; }
            else if (use_rand) { for (uint32_t d = 0; d < D; ++d) q[d] = nd(rng); unit_d(q); ok = true; }
            else if (valid) { std::memcpy(q, q_fixed, sizeof(q)); }

            double ac = ok ? std::fabs(static_cast<double>(cos_d(q, d_true))) : 0.0;
            sum_ac += ac;
            bool win = ok;
            for (int k = 0; k < 3; ++k) {
                uint32_t a = 192u + (rng() % 48u), b = 192u + (rng() % 48u);
                while (b == a) b = 192u + (rng() % 48u);
                float dd[D];
                for (uint32_t d = 0; d < D; ++d) dd[d] = cp[a * D + d] - cp[b * D + d];
                float proj = dot_d(dd, d_true);
                for (uint32_t d = 0; d < D; ++d) dd[d] -= proj * d_true[d];
                unit_d(dd);
                double dsc = ok ? std::fabs(static_cast<double>(cos_d(q, dd))) : 0.0;
                if (dsc >= ac) win = false;
            }
            if (win) hits++;
        }
        double mean_ac = sum_ac / pairs.size();
        double hit_r = static_cast<double>(hits) / pairs.size();
        std::printf("  %-22s has_csep=%d |cos(q,d_true)|=%.4f  4way_hit=%.1f%%\n",
                    name.c_str(), valid ? 1 : 0, mean_ac, 100.0 * hit_r);
        return std::make_pair(mean_ac, hit_r);
    };

    std::printf("=== Wave 7A Q1: Live V4SF v17 c_sep Second-Order Inquiry Geometry on Real Prose ===\n");
    auto r_conj = eval_vec("V17_REFL_CSEP", has_conj, csep_conj, false, false);
    auto r_abl  = eval_vec("V17_SURGICAL_ABLATED", has_abl, csep_abl, false, false);
    auto r_lin  = eval_vec("V17_LIN_HISTORY", has_lin, csep_lin, false, false);
    auto r_echo = eval_vec("RAW_OBS_ECHO", true, nullptr, true, false);
    auto r_rand = eval_vec("RANDOM_UNIT", true, nullptr, false, true);

    // --- Q2: Unresolvable Real-Prose Contradiction (Era 1 conj_curr vs Era 2 lin_curr, identical inputs) ---
    SignificanceField sf_inad(make_cfg());
    uint64_t ti = 1000ULL, si = 1ULL;
    for (uint32_t i = 0; i < 96u; ++i) {
        sf_inad.observe_transition(&cp[i * D], &cc[i * D], 1u, 1u, 1u, 1u, false, 0.0f, ti, si++);
        ti += 400ULL;
    }
    for (uint32_t i = 96u; i < 192u; ++i) {
        sf_inad.observe_transition(&cp[i * D], &lc[i * D], 1u, 1u, 1u, 1u, false, 0.0f, ti, si++);
        ti += 400ULL;
    }
    ti += 6000ULL;
    for (int sw = 0; sw < 400; ++sw) {
        ti += 250ULL;
        (void)sf_inad.maybe_retrograde_sweep(ti, si);
    }
    auto st_inad = sf_inad.stats();
    auto inq_inad = sf_inad.query_native_inquiry(ti, 1u, 1u, si);
    auto inq_conj = sf_conj.query_native_inquiry(tm, 1u, 1u, seq);

    std::printf("\n=== Wave 7A Q2: Live V4SF v17 Unresolvable Contradiction vs Resolved Earned Quiet ===\n");
    std::printf("  [RESOLVED_CONJ_PROSE] bops=%u refl_bif=%u refl_inad=%u wants_inq=%d origin=%u\n",
                sf_conj.stats().c09_bilin_ops, sf_conj.stats().c11_refl_bifurcations,
                sf_conj.stats().c11_refl_inadequacy, inq_conj.wants_to_inquire ? 1 : 0, inq_conj.inquiry_origin);
    std::printf("  [UNRESOLVABLE_MIXED ] bops=%u refl_bif=%u refl_inad=%u wants_inq=%d origin=%u\n",
                st_inad.c09_bilin_ops, st_inad.c11_refl_bifurcations,
                st_inad.c11_refl_inadequacy, inq_inad.wants_to_inquire ? 1 : 0, inq_inad.inquiry_origin);

    std::ofstream jf(out_json);
    jf << "{\n  \"experiment\": \"c11_wave7a_real_prose_csep_and_inad\",\n"
       << "  \"q1_csep_alignment\": {\n"
       << "    \"V17_REFL_CSEP\": {\"has_csep\":" << (has_conj ? "true" : "false") << ",\"abs_cos\":" << r_conj.first << ",\"hit4\":" << r_conj.second << "},\n"
       << "    \"V17_SURGICAL_ABLATED\": {\"has_csep\":" << (has_abl ? "true" : "false") << ",\"abs_cos\":" << r_abl.first << ",\"hit4\":" << r_abl.second << "},\n"
       << "    \"V17_LIN_HISTORY\": {\"has_csep\":" << (has_lin ? "true" : "false") << ",\"abs_cos\":" << r_lin.first << ",\"hit4\":" << r_lin.second << "},\n"
       << "    \"RAW_OBS_ECHO\": {\"abs_cos\":" << r_echo.first << ",\"hit4\":" << r_echo.second << "},\n"
       << "    \"RANDOM_UNIT\": {\"abs_cos\":" << r_rand.first << ",\"hit4\":" << r_rand.second << "}\n"
       << "  },\n  \"q2_inadequacy_vs_earned_quiet\": {\n"
       << "    \"resolved_conj\": {\"refl_bif\":" << sf_conj.stats().c11_refl_bifurcations
       << ",\"refl_inad\":" << sf_conj.stats().c11_refl_inadequacy
       << ",\"wants_inq\":" << (inq_conj.wants_to_inquire ? "true" : "false")
       << ",\"origin\":" << static_cast<int>(inq_conj.inquiry_origin) << "},\n"
       << "    \"unresolvable_mixed\": {\"refl_bif\":" << st_inad.c11_refl_bifurcations
       << ",\"refl_inad\":" << st_inad.c11_refl_inadequacy
       << ",\"wants_inq\":" << (inq_inad.wants_to_inquire ? "true" : "false")
       << ",\"origin\":" << static_cast<int>(inq_inad.inquiry_origin) << "}\n"
       << "  }\n}\n";
    std::printf("Saved %s\n", out_json.c_str());
    return 0;
}
