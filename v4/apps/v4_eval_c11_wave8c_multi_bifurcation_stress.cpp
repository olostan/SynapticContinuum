// SynapticContinuum V4 — Campaign 11 Wave 8C (I113):
// Multi-Bifurcation Capacity & Non-Interference Stress Test inside Live V4SF v17!
//
// V4SF v17 allocates kMaxReflNodes = 4 reflective bifurcation slots per bank.
// Question: Can ONE continuously developing V4SF v17 individual sequentially experience TWO
// distinct conjunctive worlds (World A in Era 1 -> Silence -> World B in Era 2 -> Silence)
// in orthogonal subspaces WITHOUT overwriting World A's reflective bifurcation or suffering
// catastrophic forgetting when re-tested on held-out queries from BOTH World A and World B?

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include "../runtime/significance_field.hpp"

using namespace v4;

namespace {

constexpr uint32_t D = 256u;

float dot_d(const float* a, const float* b) {
    double s = 0.0; for (uint32_t i = 0; i < D; ++i) s += a[i] * b[i]; return static_cast<float>(s);
}
float norm_d(const float* a) { return std::sqrt(std::max(0.0f, dot_d(a, a))); }
void unit_d(float* a) {
    float n = norm_d(a); if (n > 1e-9f) { float inv = 1.0f / n; for (uint32_t i = 0; i < D; ++i) a[i] *= inv; }
}
float cos_d(const float* a, const float* b) {
    float na = norm_d(a), nb = norm_d(b);
    return (na > 1e-9f && nb > 1e-9f) ? (dot_d(a, b) / (na * nb)) : 0.0f;
}

std::vector<float> make_ortho_vec(std::mt19937& rng, const std::vector<std::vector<float>>& prev) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> v(D);
    for (uint32_t d = 0; d < D; ++d) v[d] = nd(rng);
    for (const auto& p : prev) {
        float pr = dot_d(v.data(), p.data());
        for (uint32_t d = 0; d < D; ++d) v[d] -= pr * p[d];
    }
    unit_d(v.data());
    return v;
}

void gen_conj_world(std::mt19937& rng, const std::vector<float>& u1, const std::vector<float>& u2,
                    const std::vector<float>& out_lin1, const std::vector<float>& out_lin2,
                    const std::vector<float>& out_conj, uint32_t N,
                    std::vector<std::vector<float>>& X, std::vector<std::vector<float>>& Y) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    X.resize(N, std::vector<float>(D));
    Y.resize(N, std::vector<float>(D));
    for (uint32_t i = 0; i < N; ++i) {
        float a = (i % 2 == 0) ? 1.0f : -1.0f;
        float b = ((i / 2) % 2 == 0) ? 1.0f : -1.0f;
        for (uint32_t d = 0; d < D; ++d) {
            X[i][d] = 0.65f * a * u1[d] + 0.65f * b * u2[d] + 0.04f * nd(rng);
        }
        unit_d(X[i].data());
        for (uint32_t d = 0; d < D; ++d) {
            Y[i][d] = X[i][d] + 0.35f * a * out_lin1[d] + 0.35f * b * out_lin2[d] + 0.55f * (a * b) * out_conj[d];
        }
        unit_d(Y[i].data());
    }
}

SignificanceConfig make_cfg(bool reflective) {
    SignificanceConfig cfg{};
    cfg.mode = SigLawMode::META_AUTO;
    cfg.disp_law = DispositionLaw::MULTISCALE_FULL;
    cfg.c07_recon_law = ReconLaw::EXPLANATORY;
    cfg.c08_self_dev = true;
    cfg.c09_func_geom = true;
    cfg.c10_learned_epist_disp = true;
    cfg.c11_reflective = reflective;
    return cfg;
}

double eval_world(SignificanceField& sf, const std::vector<std::vector<float>>& X, const std::vector<std::vector<float>>& Y,
                  uint32_t start, uint32_t end) {
    double s_cos = 0.0;
    for (uint32_t i = start; i < end; ++i) {
        float pred[D]{}, str = 0, cb = 0;
        (void)sf.query_interpretation(X[i].data(), 1u, 1u, pred, str, cb, nullptr, false, nullptr);
        float dp[D], dt[D];
        for (uint32_t d = 0; d < D; ++d) { dp[d] = pred[d] - X[i][d]; dt[d] = Y[i][d] - X[i][d]; }
        s_cos += cos_d(dp, dt);
    }
    return s_cos / (end - start);
}

} // namespace

int main(int argc, char** argv) {
    std::string out_json = (argc > 1) ? argv[1] : "docs/campaign11_evidence/wave8c_multi_bifurcation_stress.json";
    std::mt19937 rng(11803u);

    // 10 mutually orthogonal 256D axes: 5 for World A, 5 for World B
    std::vector<std::vector<float>> axes;
    for (int k = 0; k < 10; ++k) axes.push_back(make_ortho_vec(rng, axes));

    std::vector<std::vector<float>> Xa, Ya, Xb, Yb;
    gen_conj_world(rng, axes[0], axes[1], axes[2], axes[3], axes[4], 240u, Xa, Ya);
    gen_conj_world(rng, axes[5], axes[6], axes[7], axes[8], axes[9], 240u, Xb, Yb);

    SignificanceField sf_refl(make_cfg(true));
    SignificanceField sf_norefl(make_cfg(false));
    uint64_t tm = 1000ULL, seq = 1ULL;

    // Era 1: World A (192 transitions) + Silence
    for (uint32_t i = 0; i < 192u; ++i) {
        sf_refl.observe_transition(Xa[i].data(), Ya[i].data(), 1u, 1u, 1u, 1u, false, 0.0f, tm, seq);
        sf_norefl.observe_transition(Xa[i].data(), Ya[i].data(), 1u, 1u, 1u, 1u, false, 0.0f, tm, seq);
        tm += 400ULL; seq++;
    }
    tm += 6000ULL;
    for (int sw = 0; sw < 400; ++sw) {
        tm += 250ULL;
        (void)sf_refl.maybe_retrograde_sweep(tm, seq);
        (void)sf_norefl.maybe_retrograde_sweep(tm, seq);
    }
    double a_after_e1_refl = eval_world(sf_refl, Xa, Ya, 192u, 240u);
    double a_after_e1_no   = eval_world(sf_norefl, Xa, Ya, 192u, 240u);
    uint32_t refl_after_e1 = sf_refl.stats().c11_refl_bifurcations;

    // Era 2: World B (192 transitions) + Silence
    for (uint32_t i = 0; i < 192u; ++i) {
        sf_refl.observe_transition(Xb[i].data(), Yb[i].data(), 1u, 1u, 1u, 1u, false, 0.0f, tm, seq);
        sf_norefl.observe_transition(Xb[i].data(), Yb[i].data(), 1u, 1u, 1u, 1u, false, 0.0f, tm, seq);
        tm += 400ULL; seq++;
    }
    tm += 6000ULL;
    for (int sw = 0; sw < 400; ++sw) {
        tm += 250ULL;
        (void)sf_refl.maybe_retrograde_sweep(tm, seq);
        (void)sf_norefl.maybe_retrograde_sweep(tm, seq);
    }
    double a_after_e2_refl = eval_world(sf_refl, Xa, Ya, 192u, 240u);
    double b_after_e2_refl = eval_world(sf_refl, Xb, Yb, 192u, 240u);
    double a_after_e2_no   = eval_world(sf_norefl, Xa, Ya, 192u, 240u);
    double b_after_e2_no   = eval_world(sf_norefl, Xb, Yb, 192u, 240u);
    auto st_e2 = sf_refl.stats();

    std::printf("=== Campaign 11 Wave 8C (I113): Multi-Bifurcation Capacity Stress Test in Live V4SF v17 ===\n");
    std::printf("  After Era 1 (World A): refl_bif=%u | WorldA dCos: REFL=%+.4f vs NO_REFL=%+.4f\n",
                refl_after_e1, a_after_e1_refl, a_after_e1_no);
    std::printf("  After Era 2 (World B): refl_bif=%u bops=%u mphi=%u\n",
                st_e2.c11_refl_bifurcations, st_e2.c09_bilin_ops, st_e2.c09_meta_phi_ops);
    std::printf("    World A retention dCos: REFL=%+.4f (delta=%+.4f) vs NO_REFL=%+.4f\n",
                a_after_e2_refl, a_after_e2_refl - a_after_e1_refl, a_after_e2_no);
    std::printf("    World B acquired  dCos: REFL=%+.4f vs NO_REFL=%+.4f\n",
                b_after_e2_refl, b_after_e2_no);

    std::ofstream jf(out_json);
    jf << "{\n  \"experiment\": \"c11_wave8c_multi_bifurcation_stress\",\n"
       << "  \"era1_world_a\": {\"refl_bif\":" << refl_after_e1
       << ",\"dcos_refl\":" << a_after_e1_refl << ",\"dcos_no_refl\":" << a_after_e1_no << "},\n"
       << "  \"era2_world_a_and_b\": {\"refl_bif\":" << st_e2.c11_refl_bifurcations
       << ",\"bops\":" << st_e2.c09_bilin_ops << ",\"mphi\":" << st_e2.c09_meta_phi_ops
       << ",\"world_a_dcos_refl\":" << a_after_e2_refl << ",\"world_a_dcos_no_refl\":" << a_after_e2_no
       << ",\"world_b_dcos_refl\":" << b_after_e2_refl << ",\"world_b_dcos_no_refl\":" << b_after_e2_no << "}\n}\n";
    std::printf("Saved %s\n", out_json.c_str());
    return 0;
}
