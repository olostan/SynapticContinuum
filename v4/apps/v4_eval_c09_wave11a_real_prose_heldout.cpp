// SynapticContinuum V4 — Campaign 09 Wave 11A:
// Prospective Held-Out Behavioral Verification of Live C++ SignificanceField (I84 + I83)
// on Real llama.cpp 256D Prose Embeddings!
//
// Train strictly on first 192 real prose transitions -> silence -> evaluate on last 48
// 100% UNSEEN held-out real prose transitions:
//   1. LIVE_V14_FULL (mphi >= 1, Stage-1 + Stage-2 Meta-Phi)
//   2. LIVE_V14_N64_STARVED (last 64 only -> mphi = 0, Stage-1 only!)
//   3. LIVE_V14_OP_SHAM (random sham operators)
//   4. PERSISTENCE (z_prev)
//   5. ERA1_TO_ERA2_POLAR_I83 (Era-1 train on 192 -> Era-2 35-deg rotated real prose ->
//      verify live xport >= 1 AND prospective held-out Era-2 accuracy on the 48 unseen rotated items!)

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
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

struct ArmMetrics {
    std::string name;
    uint32_t bops = 0;
    uint32_t mphi = 0;
    uint64_t xport = 0;
    float    tloss = 0.0f;
    uint64_t ho_mp_hits = 0;
    uint64_t ho_bilin_hits = 0;
    float    ho_cos_err = 0.0f;      // 1 - cos(pred, z_curr) on 48 unseen items
    float    ho_persist_err = 0.0f;  // 1 - cos(z_prev, z_curr) on 48 unseen items
    float    ho_delta_cos = 0.0f;    // cos(pred - z_prev, z_curr - z_prev) on 48 unseen items!
};

static ArmMetrics eval_arm(const std::string& name, const std::vector<float>& xp,
                           const std::vector<float>& xc, uint32_t tr_start, uint32_t tr_end,
                           uint32_t ho_start, uint32_t ho_end, bool sham, bool do_era2_rot) {
    SignificanceConfig scfg{};
    scfg.mode = SigLawMode::META_AUTO;
    scfg.disp_law = DispositionLaw::MULTISCALE_FULL;
    scfg.c07_recon_law = ReconLaw::EXPLANATORY;
    scfg.c08_self_dev = true;
    scfg.c09_func_geom = true;
    scfg.c09_op_sham = sham;
    SignificanceField sf(scfg);

    uint64_t t_ms = 1000ULL, seq = 1ULL;
    for (uint32_t i = tr_start; i < tr_end; ++i) {
        sf.observe_transition(&xp[i * 256u], &xc[i * 256u], 1u, 1u, 1u, 1u, false, 0.0f, t_ms, seq++);
        t_ms += 400ULL;
    }
    for (int sw = 0; sw < 600; ++sw) {
        t_ms += 250ULL;
        (void)sf.maybe_retrograde_sweep(t_ms, seq);
    }

    auto rot256 = [](const float* in, float* out, float th) {
        const float ct = std::cos(th), st = std::sin(th);
        for (int d = 0; d < 256; d += 2) {
            out[d]     =  ct * in[d] + st * in[d + 1];
            out[d + 1] = -st * in[d] + ct * in[d + 1];
        }
        norm256(out);
    };

    const float th_rot = do_era2_rot ? 0.610865f : 0.0f; // 35 deg
    if (do_era2_rot) {
        for (uint32_t i = tr_start; i < tr_end; ++i) {
            float rp[256], rc[256];
            rot256(&xp[i * 256u], rp, th_rot);
            rot256(&xc[i * 256u], rc, th_rot);
            sf.observe_transition(rp, rc, 1u, 1u, 1u, 1u, false, 0.0f, t_ms, seq++);
            t_ms += 400ULL;
        }
        for (int sw = 0; sw < 600; ++sw) {
            t_ms += 250ULL;
            (void)sf.maybe_retrograde_sweep(t_ms, seq);
        }
    }

    auto st_before = sf.stats();

    // Strictly prospective evaluation on 48 UNSEEN held-out transitions (zero learning during eval!)
    double sum_err = 0.0, sum_perr = 0.0, sum_dcos = 0.0;
    uint32_t n_ho = ho_end - ho_start;
    for (uint32_t i = ho_start; i < ho_end; ++i) {
        float qp[256], qc[256];
        if (do_era2_rot) {
            rot256(&xp[i * 256u], qp, th_rot);
            rot256(&xc[i * 256u], qc, th_rot);
        } else {
            std::memcpy(qp, &xp[i * 256u], sizeof(qp));
            std::memcpy(qc, &xc[i * 256u], sizeof(qc));
        }
        float out_z[V4_DIM]{};
        float str = 0.0f, cb = 0.0f;
        bool ok = sf.query_interpretation(qp, 1u, 1u, out_z, str, cb, nullptr, false, nullptr);
        if (!ok) std::memcpy(out_z, qp, sizeof(out_z));
        sum_err  += (1.0 - static_cast<double>(cos256(out_z, qc)));
        sum_perr += (1.0 - static_cast<double>(cos256(qp, qc)));
        float dp[256], dt[256];
        for (int d = 0; d < 256; ++d) {
            dp[d] = out_z[d] - qp[d];
            dt[d] = qc[d] - qp[d];
        }
        sum_dcos += static_cast<double>(cos256(dp, dt));
    }

    auto st_after = sf.stats();
    ArmMetrics m;
    m.name = name;
    m.bops = st_after.c09_bilin_ops;
    m.mphi = st_after.c09_meta_phi_ops;
    m.xport = st_after.c09_covariant_transports;
    m.tloss = st_after.c09_mean_transport_loss;
    m.ho_mp_hits = st_after.c09_meta_phi_pred_hits - st_before.c09_meta_phi_pred_hits;
    m.ho_bilin_hits = st_after.c09_bilin_pred_hits - st_before.c09_bilin_pred_hits;
    m.ho_cos_err = static_cast<float>(sum_err / n_ho);
    m.ho_persist_err = static_cast<float>(sum_perr / n_ho);
    m.ho_delta_cos = static_cast<float>(sum_dcos / n_ho);
    return m;
}

int main() {
    const std::string base = "/mnt/work/v4_scratch/campaign09/real_prose_worlds";
    std::vector<float> xp, xc;
    uint32_t n = 0;
    if (!load_bin_256(base + "/conj_prev.bin", xp, n) || !load_bin_256(base + "/conj_curr.bin", xc, n)) {
        std::fprintf(stderr, "Failed to load conj binaries\n");
        return 1;
    }

    std::vector<ArmMetrics> arms;
    arms.push_back(eval_arm("LIVE_V14_FULL_N192",            xp, xc, 0u,   192u, 192u, 240u, false, false));
    arms.push_back(eval_arm("LIVE_V14_N64_STARVED",          xp, xc, 128u, 192u, 192u, 240u, false, false));
    arms.push_back(eval_arm("LIVE_V14_OP_SHAM",              xp, xc, 0u,   192u, 192u, 240u, true,  false));
    arms.push_back(eval_arm("LIVE_V14_ERA2_ROT35_POLAR_I83", xp, xc, 0u,   192u, 192u, 240u, false, true));

    std::printf("=== WAVE 11A: PROSPECTIVE HELD-OUT (48 UNSEEN REAL PROSE ITEMS) BEHAVIORAL VERIFICATION ===\n");
    std::printf("%-30s | %4s | %4s | %5s | %6s | %6s | %8s | %8s | %9s\n",
                "Arm", "bops", "mphi", "xport", "tloss", "hoMpHt", "HO_Err", "PersErr", "DeltaCos");
    std::printf("-----------------------------------------------------------------------------------------------------\n");
    for (const auto& a : arms) {
        std::printf("%-30s | %4u | %4u | %5llu | %6.4f | %6llu | %8.5f | %8.5f | %+9.4f\n",
                    a.name.c_str(), a.bops, a.mphi,
                    static_cast<unsigned long long>(a.xport), a.tloss,
                    static_cast<unsigned long long>(a.ho_mp_hits),
                    a.ho_cos_err, a.ho_persist_err, a.ho_delta_cos);
    }

    std::ofstream jf("docs/campaign09_evidence/wave11a_real_prose_heldout_behavior.json");
    jf << "{\n  \"experiment\": \"c09_wave11a_real_prose_heldout_behavior\",\n  \"n_train\": 192,\n  \"n_heldout\": 48,\n  \"arms\": [\n";
    for (size_t i = 0; i < arms.size(); ++i) {
        const auto& a = arms[i];
        jf << "    {\"name\": \"" << a.name << "\", \"bops\": " << a.bops
           << ", \"mphi\": " << a.mphi << ", \"xport\": " << a.xport
           << ", \"tloss\": " << a.tloss << ", \"ho_mp_hits\": " << a.ho_mp_hits
           << ", \"ho_bilin_hits\": " << a.ho_bilin_hits
           << ", \"ho_cos_err\": " << a.ho_cos_err
           << ", \"ho_persist_err\": " << a.ho_persist_err
           << ", \"gain_vs_persist\": " << (a.ho_cos_err - a.ho_persist_err)
           << ", \"ho_delta_cos\": " << a.ho_delta_cos << "}"
           << (i + 1 < arms.size() ? "," : "") << "\n";
    }
    jf << "  ]\n}\n";
    return 0;
}
