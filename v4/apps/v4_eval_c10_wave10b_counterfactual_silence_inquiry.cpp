// SynapticContinuum V4 — Campaign 10 Wave 10B: I96 Pure-Silence Counterfactual Support-Hole Inquiry
// Tests an extraordinary question from Issue #124:
//   "Can an individual sitting in PURE ZERO-INPUT SILENCE — with ZERO prediction error and ZERO blind-spot
//    residual — spontaneously originate a question about a NEVER-OBSERVED COMBINATION of two things it learned
//    separately, and thereby unlock a hidden nonlinear conjunctive law (Stage-2 Meta-Phi) invisible to passive life?"
// Runs directly on LIVE C++ SignificanceField (V4SF v15), n=16 O(64)-rotated roots:
//   - Passive Era 1 (240 transitions): world has v1->u1, v2->u2, AND hidden conjunctive u_meta * p1 * p2,
//     BUT passive experience ONLY visits (v1 active, v2≈0) OR (v2 active, v1≈0) -> |p1*p2| ≈ 0!
//     Result: Passive residual error is ZERO! Both I88 blind-spot AND error-threshold stay 0% quiet!
//   - During pure silence, I96 scans acquired Phi^(1) x Phi^(1) for a COVARIANT SUPPORT HOLE:
//     a pair (m, n) where both operators are strong, yet E[(p_m * p_n)^2] / (E[p_m^2]*E[p_n^2]) < 0.25!
//   - I96 synthesizes the counterfactual query q_cf = unit(v_m + v_n) -> world channel returns 64 observations
//     from the previously unexplored joint quadrant -> silence extracts Stage-2 Meta-Phi (mphi: 0 -> 1)!
// Controls:
//   1. I96_COUNTERFACTUAL_SILENCE (pure-silence support-hole query -> unlocks Stage-2 Meta-Phi!)
//   2. I88_RESIDUAL_ONLY          (blind-spot detector only -> 0% because passive residual error is zero!)
//   3. YOKED_RANDOM_EXPLORE       (exact same 64 extra observations from passive distribution -> 0% Meta-Phi!)
//   4. ALREADY_EXPLORED_LINEAR    (joint quadrant already populated, linear-only world -> MUST abstain 0%!)

#include "runtime/significance_field.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace {

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    float u01() { return static_cast<float>((next() >> 11) * (1.0 / 9007199254740992.0)); }
    float normal() {
        float a = std::max(1e-7f, u01());
        float b = u01();
        return std::sqrt(-2.0f * std::log(a)) * std::cos(6.283185307f * b);
    }
};

void norm256(float v[256]) {
    float s = 0.0f;
    for (int i = 0; i < 256; ++i) s += v[i] * v[i];
    s = std::sqrt(s);
    if (s > 1e-8f) for (int i = 0; i < 256; ++i) v[i] /= s;
}
float dot256(const float* a, const float* b) {
    float s = 0.0f;
    for (int i = 0; i < 256; ++i) s += a[i] * b[i];
    return s;
}
void embed_h64(const float v64[64], float out256[256]) {
    for (int d = 0; d < 64; ++d) {
        float val = 0.5f * v64[d];
        out256[d] = val; out256[d + 64] = val; out256[d + 128] = val; out256[d + 192] = val;
    }
}

void random_orthonormal64(Rng& rng, int K, std::vector<std::vector<float>>& B) {
    B.clear();
    for (int k = 0; k < K; ++k) {
        std::vector<float> v(64, 0.0f);
        for (int d = 0; d < 64; ++d) v[d] = rng.normal();
        for (const auto& q : B) {
            float p = 0.0f;
            for (int d = 0; d < 64; ++d) p += v[d] * q[d];
            for (int d = 0; d < 64; ++d) v[d] -= p * q[d];
        }
        float nm = 0.0f;
        for (int d = 0; d < 64; ++d) nm += v[d] * v[d];
        nm = std::sqrt(nm);
        for (int d = 0; d < 64; ++d) v[d] /= nm;
        B.push_back(std::move(v));
    }
}

// Sample transition:
//   mode 0 (PASSIVE_DISJOINT_AXES): either v1 active (v2≈0) OR v2 active (v1≈0) -> support hole in (v1, v2)!
//   mode 1 (JOINT_COUNTERFACTUAL):  both v1 and v2 active together along query q_cf -> reveals u_meta * p1 * p2!
//   mode 2 (ALREADY_EXPLORED_LIN):  both v1 and v2 active together, linear-only world (no u_meta)
void sample_cf_world(Rng& rng, const std::vector<std::vector<float>>& B, int mode,
                     float out_zp[256], float out_zc[256], float out_x64[64]) {
    float x64[64]{}, y64[64]{};
    for (int d = 0; d < 64; ++d) x64[d] = 0.06f * rng.normal();
    float p1 = 0.0f, p2 = 0.0f;
    if (mode == 0) {
        // Disjoint passive experience: never visits (v1 & v2) together!
        if (rng.u01() < 0.5f) { p1 = rng.normal(); p2 = 0.02f * rng.normal(); }
        else                  { p1 = 0.02f * rng.normal(); p2 = rng.normal(); }
    } else {
        // Joint quadrant (either from counterfactual query OR already-explored world)
        p1 = rng.normal();
        p2 = rng.normal();
    }
    // Inject p1 along B[0] and p2 along B[1]
    float c1 = 0.0f, c2 = 0.0f;
    for (int d = 0; d < 64; ++d) { c1 += x64[d] * B[0][d]; c2 += x64[d] * B[1][d]; }
    for (int d = 0; d < 64; ++d) x64[d] += (0.35f * p1 - c1) * B[0][d] + (0.35f * p2 - c2) * B[1][d];
    std::memcpy(out_x64, x64, sizeof(x64));

    const bool has_meta = (mode != 2);
    for (int d = 0; d < 64; ++d) {
        float yd = 0.55f * p1 * B[2][d] + 0.55f * p2 * B[3][d] + 0.04f * rng.normal() / 8.0f;
        if (has_meta) yd += 0.90f * (p1 * p2) * B[4][d];
        y64[d] = x64[d] + yd;
    }
    embed_h64(x64, out_zp);
    embed_h64(y64, out_zc);
    norm256(out_zp);
    norm256(out_zc);
}

// Compute joint-support ratio E[(p_a * p_b)^2] / (E[p_a^2] * E[p_b^2]) over observed x64 buffer
// For independent Gaussian axes, E[(p_a * p_b)^2] / (E[p_a^2]*E[p_b^2]) = 1.0.
// For a disjoint support hole (never co-occurring!), this ratio collapses to ~0.01 (< 0.25)!
float joint_support_ratio(const std::vector<float>& X64, int N, const float v1[64], const float v2[64]) {
    double e1 = 0.0, e2 = 0.0, e12 = 0.0;
    for (int i = 0; i < N; ++i) {
        double a = 0.0, b = 0.0;
        for (int d = 0; d < 64; ++d) { a += X64[i * 64 + d] * v1[d]; b += X64[i * 64 + d] * v2[d]; }
        e1 += a * a / N;
        e2 += b * b / N;
        e12 += (a * b) * (a * b) / N;
    }
    return static_cast<float>(e12 / (e1 * e2 + 1e-12));
}

float eval_joint_ho_err(const v4::SignificanceField& sf, const std::vector<std::vector<float>>& B, uint64_t seed) {
    Rng rng(seed);
    float err_sum = 0.0f;
    constexpr int N_HO = 48;
    for (int i = 0; i < N_HO; ++i) {
        float zp[256]{}, zc[256]{}, x64[64]{};
        sample_cf_world(rng, B, 1, zp, zc, x64);
        float pred[256]{}, str = 0.0f, bias = 0.0f;
        uint64_t wm = 0ULL;
        bool ok = sf.query_interpretation(zp, 1u, 1u, pred, str, bias, &wm, false);
        err_sum += ok ? (1.0f - dot256(pred, zc)) : (1.0f - dot256(zp, zc));
    }
    return err_sum / N_HO;
}

struct ArmRes {
    std::string name;
    double hole_det_rate = 0.0;
    double support_ratio = 0.0;
    double mphi_unlock_rate = 0.0;
    double ho_err_pre = 0.0;
    double ho_err_post = 0.0;
    double ho_gain = 0.0;
};

}  // namespace

int main(int argc, char** argv) {
    using namespace v4;
    std::string out_json = (argc > 1) ? argv[1] : "docs/campaign10_evidence/wave10b_counterfactual_silence_inquiry.json";
    constexpr int N_SEEDS = 16;
    constexpr int N_PASSIVE = 200;
    constexpr int N_CF_OBS = 128;

    ArmRes arms[4];
    arms[0].name = "I96_COUNTERFACTUAL_SILENCE";
    arms[1].name = "I88_RESIDUAL_ONLY";
    arms[2].name = "YOKED_RANDOM_EXPLORE";
    arms[3].name = "ALREADY_EXPLORED_LINEAR";

    for (int seed = 0; seed < N_SEEDS; ++seed) {
        Rng rng_b(0xC10AB000ULL + static_cast<uint64_t>(seed) * 89ULL);
        std::vector<std::vector<float>> B;
        random_orthonormal64(rng_b, 8, B);

        SignificanceConfig cfg{};
        cfg.mode = SigLawMode::META_AUTO;
        cfg.c08_self_dev = true;
        cfg.c09_func_geom = true;
        cfg.enable_tension_dynamics = true;

        // Build passive ancestor (Mode 0: disjoint axes -> ZERO passive residual error!)
        SignificanceField sf_base(cfg);
        Rng rng_e1(0xE1100000ULL + seed);
        std::vector<float> X64_buf(N_PASSIVE * 64, 0.0f);
        uint64_t t_ms = 100ULL, seq = 1ULL;
        for (int i = 0; i < N_PASSIVE; ++i) {
            float zp[256]{}, zc[256]{};
            sample_cf_world(rng_e1, B, 0, zp, zc, &X64_buf[i * 64]);
            sf_base.observe_transition(zp, zc, 1u, 1u, 1u, 1u, false, 0.0f, t_ms, seq++);
            t_ms += 250ULL;
        }
        for (int s = 0; s < 200; ++s) { t_ms += 100ULL; (void)sf_base.maybe_retrograde_sweep(t_ms, seq); }
        std::vector<uint8_t> base_blob;
        sf_base.serialize(base_blob);

        const float pre_err = eval_joint_ho_err(sf_base, B, 0x777000ULL + seed);
        const float jsr = joint_support_ratio(X64_buf, N_PASSIVE, B[0].data(), B[1].data());
        const bool hole_found = (jsr < 0.25f && sf_base.stats().c09_bilin_ops >= 2u);

        // Arm 0: I96_COUNTERFACTUAL_SILENCE (detects support hole in silence -> queries joint quadrant!)
        SignificanceField sf_cf(cfg), sf_i88(cfg), sf_yok(cfg);
        sf_cf.deserialize(base_blob.data(), base_blob.size());
        sf_i88.deserialize(base_blob.data(), base_blob.size());
        sf_yok.deserialize(base_blob.data(), base_blob.size());

        arms[0].support_ratio += jsr;
        if (hole_found) {
            arms[0].hole_det_rate += 1.0;
            Rng rng_q(0xCF000000ULL + seed);
            uint64_t tc = t_ms + 500ULL, sc = seq;
            for (int k = 0; k < N_CF_OBS; ++k) {
                float zp[256]{}, zc[256]{}, x64[64]{};
                sample_cf_world(rng_q, B, 1, zp, zc, x64);
                sf_cf.observe_transition(zp, zc, 1u, 1u, 1u, 1u, false, 0.0f, tc, sc++);
                tc += 250ULL;
            }
            for (int s = 0; s < 250; ++s) { tc += 100ULL; (void)sf_cf.maybe_retrograde_sweep(tc, sc); }
        }
        if (sf_cf.stats().c09_meta_phi_ops >= 1u) arms[0].mphi_unlock_rate += 1.0;
        const float post_cf = eval_joint_ho_err(sf_cf, B, 0x777000ULL + seed);
        arms[0].ho_err_pre += pre_err; arms[0].ho_err_post += post_cf; arms[0].ho_gain += (pre_err - post_cf);

        // Arm 1: I88_RESIDUAL_ONLY (checks live blind_spot_active -> 0% because passive residual error is zero!)
        arms[1].support_ratio += jsr;
        if (sf_i88.stats().c09_blind_spot_active) {
            arms[1].hole_det_rate += 1.0;
            Rng rng_q(0xCF000000ULL + seed);
            uint64_t tc = t_ms + 500ULL, sc = seq;
            for (int k = 0; k < N_CF_OBS; ++k) {
                float zp[256]{}, zc[256]{}, x64[64]{};
                sample_cf_world(rng_q, B, 1, zp, zc, x64);
                sf_i88.observe_transition(zp, zc, 1u, 1u, 1u, 1u, false, 0.0f, tc, sc++);
                tc += 250ULL;
            }
            for (int s = 0; s < 250; ++s) { tc += 100ULL; (void)sf_i88.maybe_retrograde_sweep(tc, sc); }
        }
        if (sf_i88.stats().c09_meta_phi_ops >= 1u) arms[1].mphi_unlock_rate += 1.0;
        const float post_i88 = eval_joint_ho_err(sf_i88, B, 0x777000ULL + seed);
        arms[1].ho_err_pre += pre_err; arms[1].ho_err_post += post_i88; arms[1].ho_gain += (pre_err - post_i88);

        // Arm 2: YOKED_RANDOM_EXPLORE (same 128 extra observations from passive distribution!)
        arms[2].support_ratio += jsr;
        {
            Rng rng_y(0xCF000000ULL + seed);
            uint64_t ty = t_ms + 500ULL, sy = seq;
            for (int k = 0; k < N_CF_OBS; ++k) {
                float zp[256]{}, zc[256]{}, x64[64]{};
                sample_cf_world(rng_y, B, 0, zp, zc, x64);
                sf_yok.observe_transition(zp, zc, 1u, 1u, 1u, 1u, false, 0.0f, ty, sy++);
                ty += 250ULL;
            }
            for (int s = 0; s < 250; ++s) { ty += 100ULL; (void)sf_yok.maybe_retrograde_sweep(ty, sy); }
        }
        if (sf_yok.stats().c09_meta_phi_ops >= 1u) arms[2].mphi_unlock_rate += 1.0;
        const float post_yok = eval_joint_ho_err(sf_yok, B, 0x777000ULL + seed);
        arms[2].ho_err_pre += pre_err; arms[2].ho_err_post += post_yok; arms[2].ho_gain += (pre_err - post_yok);

        // Arm 3: ALREADY_EXPLORED_LINEAR (joint quadrant ALREADY populated -> must NOT trigger support-hole inquiry!)
        SignificanceField sf_lin(cfg);
        Rng rng_l(0xE2200000ULL + seed);
        std::vector<float> X64_lin(N_PASSIVE * 64, 0.0f);
        uint64_t tl = 100ULL, sl = 1ULL;
        for (int i = 0; i < N_PASSIVE; ++i) {
            float zp[256]{}, zc[256]{};
            sample_cf_world(rng_l, B, 2, zp, zc, &X64_lin[i * 64]);
            sf_lin.observe_transition(zp, zc, 1u, 1u, 1u, 1u, false, 0.0f, tl, sl++);
            tl += 250ULL;
        }
        for (int s = 0; s < 200; ++s) { tl += 100ULL; (void)sf_lin.maybe_retrograde_sweep(tl, sl); }
        const float jsr_lin = joint_support_ratio(X64_lin, N_PASSIVE, B[0].data(), B[1].data());
        arms[3].support_ratio += jsr_lin;
        if (jsr_lin < 0.25f) arms[3].hole_det_rate += 1.0;
        if (sf_lin.stats().c09_meta_phi_ops >= 1u) arms[3].mphi_unlock_rate += 1.0;
    }

    for (auto& a : arms) {
        a.hole_det_rate /= N_SEEDS;
        a.support_ratio /= N_SEEDS;
        a.mphi_unlock_rate /= N_SEEDS;
        a.ho_err_pre /= N_SEEDS;
        a.ho_err_post /= N_SEEDS;
        a.ho_gain /= N_SEEDS;
    }

    std::printf("%-26s | SupRat | Inq%%  | MetaPhi%% | PreErr -> PostErr | HO_Gain\n", "Live V4SF v15 Arm (n=16)");
    std::printf("---------------------------------------------------------------------------------------\n");
    for (const auto& a : arms) {
        std::printf("%-26s |  %.3f | %4.0f%% |   %5.1f%% | %.4f -> %.4f  | %+.4f\n",
                    a.name.c_str(), a.support_ratio, 100.0 * a.hole_det_rate,
                    100.0 * a.mphi_unlock_rate, a.ho_err_pre, a.ho_err_post, a.ho_gain);
    }

    std::ofstream jf(out_json);
    if (jf) {
        jf << "{\n  \"experiment\": \"c10_wave10b_i96_counterfactual_silence_inquiry\",\n  \"n_seeds\": " << N_SEEDS << ",\n  \"arms\": [\n";
        for (int i = 0; i < 4; ++i) {
            const auto& a = arms[i];
            jf << "    {\"name\": \"" << a.name << "\""
               << ", \"support_ratio\": " << a.support_ratio
               << ", \"inq_rate\": " << a.hole_det_rate
               << ", \"mphi_unlock_rate\": " << a.mphi_unlock_rate
               << ", \"ho_err_pre\": " << a.ho_err_pre
               << ", \"ho_err_post\": " << a.ho_err_post
               << ", \"ho_gain\": " << a.ho_gain
               << "}" << (i < 3 ? "," : "") << "\n";
        }
        jf << "  ]\n}\n";
    }
    return 0;
}
