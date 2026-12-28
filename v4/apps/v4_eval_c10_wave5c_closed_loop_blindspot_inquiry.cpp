// SynapticContinuum V4 — Campaign 10 Wave 5C: Closed-Loop Live V4SF v15 Blind-Spot Inquiry -> Mastery -> Earned Quiet
// Closes the ENTIRE reciprocal causal loop of Issue #124 inside the LIVE C++ SignificanceField (V4SF v15):
//   Experience (hidden localized law gated by v_hide) -> Live I88 Blind-Spot Detection ->
//   query_native_inquiry() (origin == 1, query_z256 = c10_bs_cue_256) ->
//   Bounded Nonlinguistic World Channel (returns targeted observations around query_z256) ->
//   Silence Reorganization -> Held-out mastery on the previously-blind subspace + Earned Quiet!
// Matched Causal Controls (n=16 O(64)-rotated roots):
//   1. CLOSED_LOOP_I88_NATIVE  (uses live V4SF v15 query_native_inquiry() to direct channel sampling)
//   2. YOKED_PASSIVE_RANDOM    (exact same # of extra channel observations from random world states!)
//   3. SILENCE_ONLY_NO_CHAN    (no extra channel observations)
//   4. NOISY_TV_ABSTENTION     (high-variance unlearnable Noisy TV -> verifies 0 inquiries & 100% quiet!)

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
void proj_h64(const float z256[256], float out64[64]) {
    for (int d = 0; d < 64; ++d)
        out64[d] = 0.5f * (z256[d] + z256[d + 64] + z256[d + 128] + z256[d + 192]);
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

// Generate a world transition in the blind-spot world:
//   Base linear laws: v1 -> u1, v2 -> u2
//   Hidden localized law (only active when ph = <x, v_hide> > 0.45):
//     In passive Era 1 (reveal_hidden_cue = false): the distinguishing factor s_hid in {-1,+1} is UNOBSERVED,
//       so E[yd | x] = 0 along u_bs -> Stage-1 CANNOT learn it (bops=2), while I88 detects the localized blind spot!
//     When the individual queries the bounded channel around v_hide (reveal_hidden_cue = true):
//       the channel provides an additional view exposing s_hid * B[6] whenever ph > 0.45,
//       allowing the individual to acquire the missing B[6] -> B[4] operator during silence!
void sample_world_transition(Rng& rng, const std::vector<std::vector<float>>& B,
                             const float* bias_dir64, float bias_strength,
                             bool is_noisy_tv, bool reveal_hidden_cue,
                             float out_zp[256], float out_zc[256]) {
    float x64[64]{}, y64[64]{};
    for (int d = 0; d < 64; ++d) x64[d] = rng.normal() / 8.0f;
    if (bias_dir64 && bias_strength > 0.0f) {
        for (int d = 0; d < 64; ++d) x64[d] += bias_strength * bias_dir64[d];
    }
    float p1 = 0, p2 = 0, ph = 0;
    for (int d = 0; d < 64; ++d) {
        p1 += x64[d] * B[0][d] * 8.0f;
        p2 += x64[d] * B[1][d] * 8.0f;
        ph += x64[d] * B[5][d] * 8.0f;
    }
    float s_hid = (rng.u01() < 0.5f) ? 1.0f : -1.0f;
    float tv_amp = rng.normal();
    // If channel reveals the additional view (or during held-out evaluation where cue is present):
    if (reveal_hidden_cue && ph > 0.45f) {
        for (int d = 0; d < 64; ++d) x64[d] += 0.35f * s_hid * B[6][d];
    }
    for (int d = 0; d < 64; ++d) {
        float yd = 0.55f * p1 * B[2][d] + 0.55f * p2 * B[3][d] + 0.06f * rng.normal() / 8.0f;
        if (is_noisy_tv) {
            yd += 1.35f * tv_amp * B[4][d]; // Unconditioned rank-1 Noisy TV!
        } else if (ph > 0.45f) {
            yd += 1.35f * s_hid * B[4][d];  // Zero-mean hidden-factor law (invisible to Stage-1 until B[6] observed!)
        }
        y64[d] = x64[d] + yd;
    }
    embed_h64(x64, out_zp);
    embed_h64(y64, out_zc);
    norm256(out_zp);
    norm256(out_zc);
}

// Evaluate held-out prediction error specifically on the hidden blind-spot regime (ph > 0.45, with cue B[6] present)!
float eval_blindspot_regime_err(const v4::SignificanceField& sf, const std::vector<std::vector<float>>& B, uint64_t seed) {
    Rng rng(seed);
    float err_sum = 0.0f;
    constexpr int N_HO = 48;
    for (int i = 0; i < N_HO; ++i) {
        float zp[256]{}, zc[256]{};
        sample_world_transition(rng, B, B[5].data(), 0.28f, false, true, zp, zc);
        float pred[256]{};
        float str = 0.0f, bias = 0.0f;
        uint64_t wm = 0ULL;
        bool ok = sf.query_interpretation(zp, 1u, 1u, pred, str, bias, &wm, false);
        float err = ok ? (1.0f - dot256(pred, zc)) : (1.0f - dot256(zp, zc));
        err_sum += err;
    }
    return err_sum / N_HO;
}

struct ArmRes {
    std::string name;
    double bs_detect_rate = 0.0;
    double geom_inq_fired = 0.0;
    double query_v_cos = 0.0;
    double ho_err_pre = 0.0;
    double ho_err_post = 0.0;
    double ho_gain = 0.0;
    double bops_pre = 0.0;
    double bops_post = 0.0;
};

}  // namespace

int main(int argc, char** argv) {
    using namespace v4;
    std::string out_json = (argc > 1) ? argv[1] : "docs/campaign10_evidence/wave5c_closed_loop_blindspot_inquiry.json";
    constexpr int N_SEEDS = 16;
    constexpr int N_INIT = 220;
    constexpr int N_CHANNEL_OBS = 48; // Targeted observations returned when an inquiry fires

    ArmRes arms[4];
    arms[0].name = "CLOSED_LOOP_I88_NATIVE";
    arms[1].name = "YOKED_PASSIVE_RANDOM";
    arms[2].name = "SILENCE_ONLY_NO_CHAN";
    arms[3].name = "NOISY_TV_ABSTENTION";

    for (int seed = 0; seed < N_SEEDS; ++seed) {
        Rng rng_b(0xC105C000ULL + static_cast<uint64_t>(seed) * 71ULL);
        std::vector<std::vector<float>> B;
        random_orthonormal64(rng_b, 8, B);

        SignificanceConfig cfg{};
        cfg.mode = SigLawMode::META_AUTO;
        cfg.c08_self_dev = true;
        cfg.c09_func_geom = true;
        cfg.enable_tension_dynamics = true;
        cfg.inquiry_threshold = 0.20f;

        // Shared Era-1 experience for Arms 0, 1, 2 (structured rare blind spot)
        SignificanceField sf_base(cfg);
        Rng rng_e1(0xE1000000ULL + static_cast<uint64_t>(seed));
        uint64_t t_ms = 100ULL, seq = 1ULL;
        for (int i = 0; i < N_INIT; ++i) {
            float zp[256]{}, zc[256]{};
            sample_world_transition(rng_e1, B, nullptr, 0.0f, false, false, zp, zc);
            sf_base.observe_transition(zp, zc, 1u, 1u, 1u, 1u, false, 0.0f, t_ms, seq++);
            t_ms += 250ULL;
        }
        for (int s = 0; s < 220; ++s) { t_ms += 100ULL; (void)sf_base.maybe_retrograde_sweep(t_ms, seq); }
        std::vector<uint8_t> base_blob;
        sf_base.serialize(base_blob);

        // Fork identical Era-1 ancestor into Arms 0, 1, 2!
        SignificanceField sf_nat(cfg), sf_yok(cfg), sf_sil(cfg);
        sf_nat.deserialize(base_blob.data(), base_blob.size());
        sf_yok.deserialize(base_blob.data(), base_blob.size());
        sf_sil.deserialize(base_blob.data(), base_blob.size());

        const float pre_err = eval_blindspot_regime_err(sf_base, B, 0x999000ULL + seed);
        const uint32_t pre_bops = sf_base.stats().c09_bilin_ops;

        // Arm 0: Live V4SF v15 query_native_inquiry()!
        auto prop = sf_nat.query_native_inquiry(t_ms + 500ULL, 1u, 1u, seq);
        const bool nat_fired = (prop.wants_to_inquire && prop.inquiry_origin == 1u);
        if (sf_base.stats().c09_blind_spot_active) arms[0].bs_detect_rate += 1.0;
        if (nat_fired) {
            arms[0].geom_inq_fired += 1.0;
            float q64[64]{};
            proj_h64(prop.query_z256, q64);
            float qn = 0.0f;
            for (int d = 0; d < 64; ++d) qn += q64[d] * q64[d];
            qn = std::sqrt(qn);
            if (qn > 1e-6f) for (int d = 0; d < 64; ++d) q64[d] /= qn;
            float vcos = 0.0f;
            for (int d = 0; d < 64; ++d) vcos += q64[d] * B[5][d];
            arms[0].query_v_cos += vcos; // Signed cosine (ZERO oracle sign flip!)

            // Channel returns N_CHANNEL_OBS targeted observations around submitted q64 directly (zero oracle sign!)
            Rng rng_ch(0xC4000000ULL + seed);
            uint64_t tn = t_ms + 1000ULL, sn = seq;
            for (int k = 0; k < N_CHANNEL_OBS; ++k) {
                float zp[256]{}, zc[256]{};
                sample_world_transition(rng_ch, B, q64, 0.28f, false, true, zp, zc);
                sf_nat.observe_transition(zp, zc, 1u, 1u, 1u, 1u, false, 0.0f, tn, sn++);
                tn += 250ULL;
            }
            for (int s = 0; s < 220; ++s) { tn += 100ULL; (void)sf_nat.maybe_retrograde_sweep(tn, sn); }

            // Arm 1: YOKED_PASSIVE_RANDOM receives EXACT SAME N_CHANNEL_OBS from random world states!
            Rng rng_yk(0xC4000000ULL + seed);
            uint64_t ty = t_ms + 1000ULL, sy = seq;
            for (int k = 0; k < N_CHANNEL_OBS; ++k) {
                float zp[256]{}, zc[256]{};
                sample_world_transition(rng_yk, B, nullptr, 0.0f, false, true, zp, zc);
                sf_yok.observe_transition(zp, zc, 1u, 1u, 1u, 1u, false, 0.0f, ty, sy++);
                ty += 250ULL;
            }
            for (int s = 0; s < 220; ++s) { ty += 100ULL; (void)sf_yok.maybe_retrograde_sweep(ty, sy); }
        }
        // Arm 2: SILENCE_ONLY_NO_CHAN (equal silence sweeps, zero extra channel observations)
        {
            uint64_t ts = t_ms + 1000ULL;
            for (int s = 0; s < 220; ++s) { ts += 100ULL; (void)sf_sil.maybe_retrograde_sweep(ts, seq); }
        }

        const float post_nat = eval_blindspot_regime_err(sf_nat, B, 0x999000ULL + seed);
        const float post_yok = eval_blindspot_regime_err(sf_yok, B, 0x999000ULL + seed);
        const float post_sil = eval_blindspot_regime_err(sf_sil, B, 0x999000ULL + seed);

        arms[0].ho_err_pre += pre_err; arms[0].ho_err_post += post_nat; arms[0].ho_gain += (pre_err - post_nat);
        arms[0].bops_pre += pre_bops;  arms[0].bops_post += sf_nat.stats().c09_bilin_ops;

        arms[1].ho_err_pre += pre_err; arms[1].ho_err_post += post_yok; arms[1].ho_gain += (pre_err - post_yok);
        arms[1].bops_pre += pre_bops;  arms[1].bops_post += sf_yok.stats().c09_bilin_ops;

        arms[2].ho_err_pre += pre_err; arms[2].ho_err_post += post_sil; arms[2].ho_gain += (pre_err - post_sil);
        arms[2].bops_pre += pre_bops;  arms[2].bops_post += sf_sil.stats().c09_bilin_ops;

        // Arm 3: NOISY_TV_ABSTENTION (unlearnable rank-1 Noisy TV -> must stay 0% inquiries!)
        SignificanceField sf_tv(cfg);
        Rng rng_tv(0x7F000000ULL + seed);
        uint64_t ttv = 100ULL, stv = 1ULL;
        for (int i = 0; i < N_INIT; ++i) {
            float zp[256]{}, zc[256]{};
            sample_world_transition(rng_tv, B, nullptr, 0.0f, true, false, zp, zc);
            sf_tv.observe_transition(zp, zc, 1u, 1u, 1u, 1u, false, 0.0f, ttv, stv++);
            ttv += 250ULL;
        }
        for (int s = 0; s < 220; ++s) { ttv += 100ULL; (void)sf_tv.maybe_retrograde_sweep(ttv, stv); }
        auto ptv = sf_tv.query_native_inquiry(ttv + 500ULL, 1u, 1u, stv);
        if (sf_tv.stats().c09_blind_spot_active) arms[3].bs_detect_rate += 1.0;
        if (ptv.wants_to_inquire && ptv.inquiry_origin == 1u) arms[3].geom_inq_fired += 1.0;
        arms[3].bops_pre += sf_tv.stats().c09_bilin_ops;
        arms[3].bops_post += sf_tv.stats().c09_bilin_ops;
    }

    if (arms[0].geom_inq_fired > 0.5) arms[0].query_v_cos /= arms[0].geom_inq_fired;
    for (auto& a : arms) {
        a.bs_detect_rate /= N_SEEDS;
        a.geom_inq_fired /= N_SEEDS;
        a.ho_err_pre /= N_SEEDS;
        a.ho_err_post /= N_SEEDS;
        a.ho_gain /= N_SEEDS;
        a.bops_pre /= N_SEEDS;
        a.bops_post /= N_SEEDS;
    }

    std::printf("%-24s | BSDet%% | Inq%%  | qCosV | PreErr -> PostErr |  HO_Gain | Bops Pre->Post\n", "Live V4SF v15 Arm (n=16)");
    std::printf("-------------------------------------------------------------------------------------------------\n");
    for (const auto& a : arms) {
        std::printf("%-24s | %5.1f%% | %4.1f%% | %.3f | %.4f -> %.4f  | %+.4f | %.2f -> %.2f\n",
                    a.name.c_str(), 100.0 * a.bs_detect_rate, 100.0 * a.geom_inq_fired, a.query_v_cos,
                    a.ho_err_pre, a.ho_err_post, a.ho_gain, a.bops_pre, a.bops_post);
    }

    std::ofstream jf(out_json);
    if (jf) {
        jf << "{\n  \"experiment\": \"c10_wave5c_closed_loop_blindspot_inquiry\",\n  \"n_seeds\": " << N_SEEDS << ",\n  \"arms\": [\n";
        for (int i = 0; i < 4; ++i) {
            const auto& a = arms[i];
            jf << "    {\"name\": \"" << a.name << "\""
               << ", \"bs_detect_rate\": " << a.bs_detect_rate
               << ", \"geom_inq_rate\": " << a.geom_inq_fired
               << ", \"query_v_cos\": " << a.query_v_cos
               << ", \"ho_err_pre\": " << a.ho_err_pre
               << ", \"ho_err_post\": " << a.ho_err_post
               << ", \"ho_gain\": " << a.ho_gain
               << ", \"bops_pre\": " << a.bops_pre
               << ", \"bops_post\": " << a.bops_post
               << "}" << (i < 3 ? "," : "") << "\n";
        }
        jf << "  ]\n}\n";
    }
    return 0;
}
