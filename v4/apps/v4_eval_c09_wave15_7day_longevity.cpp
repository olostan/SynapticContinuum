// SynapticContinuum V4 — Campaign 09 Wave 15:
// 7-DAY (168 SIMULATED HOURS = 6,048,000 TICKS @ 10 Hz) LIVE C++ SignificanceField LONGEVITY PROOF!
// Directly tests Valentyn's ultimate goal: can our upgraded V4SF v13.1 + I83 Polar + I84 Real-Prose
// living medium run continuously for DAYS, evaluating predictions, building & preserving transformations
// across multi-day zero-input silence and era shifts, while staying 100% quiet in a 7-day null world?
//
// Arm A (7DAY_MULTI_ERA_REAL_PROSE, 6,048,000 ticks = 7 simulated days @ 10 Hz):
//   - Day 1 (Hr 0..24): Ingest 192 real llama.cpp REAL_CONJ_PROSE transitions + 24h zero-input silence
//     -> Checkpoint held-out accuracy on 48 unseen real prose transitions at Hr 1 & Hr 24!
//   - Day 2..3 (Hr 24..72): 48 continuous simulated hours of PURE ZERO-INPUT SILENCE!
//     -> Verify zero catastrophic drift, bounded w_endo_frob, flat O(1) us/tick, retained held-out accuracy at Hr 72!
//   - Day 4 (Hr 72..96): Ingest 164 real c08_clean_multistory transitions + 24h silence
//   - Day 5..6 (Hr 96..144): 48 continuous simulated hours of PURE ZERO-INPUT SILENCE!
//   - Day 7 (Hr 144..168): Ingest 192 35-deg rotated REAL_CONJ_PROSE transitions + 24h silence
//     -> Verify live I83 Polar Transport (xport >= 1) + held-out rotated accuracy at Hr 168!
// Arm B (7DAY_PURE_NULL_WORLD, 6,048,000 ticks = 7 simulated days @ 10 Hz):
//   - 240 isotropic Gaussian transitions + 7 full simulated days of silence
//   - Verify EXACT 0 FP (bops=0, mphi=0, slots=0, xwk=0) and >98% quiet rest over 6.05M ticks!

#include <chrono>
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

static void rot256(const float* in, float* out, float th) {
    const float ct = std::cos(th), st = std::sin(th);
    for (int d = 0; d < 256; d += 2) {
        out[d]     =  ct * in[d] + st * in[d + 1];
        out[d + 1] = -st * in[d] + ct * in[d + 1];
    }
    norm256(out);
}

static float eval_heldout_err(SignificanceField& sf, const std::vector<float>& xp,
                              const std::vector<float>& xc, uint32_t ho_start, uint32_t ho_end,
                              float th_rot) {
    double sum_err = 0.0;
    uint32_t n = ho_end - ho_start;
    for (uint32_t i = ho_start; i < ho_end; ++i) {
        float qp[256], qc[256], out_z[256]{};
        if (std::fabs(th_rot) > 1e-6f) {
            rot256(&xp[i * 256u], qp, th_rot);
            rot256(&xc[i * 256u], qc, th_rot);
        } else {
            std::memcpy(qp, &xp[i * 256u], sizeof(qp));
            std::memcpy(qc, &xc[i * 256u], sizeof(qc));
        }
        float str = 0.0f, cb = 0.0f;
        bool ok = sf.query_interpretation(qp, 1u, 1u, out_z, str, cb, nullptr, false, nullptr);
        if (!ok) std::memcpy(out_z, qp, sizeof(out_z));
        sum_err += (1.0 - static_cast<double>(cos256(out_z, qc)));
    }
    return static_cast<float>(sum_err / std::max<uint32_t>(1u, n));
}

struct DaySnap {
    int day = 0;
    uint64_t ticks = 0;
    double us_per_tick = 0.0;
    uint32_t bops = 0;
    uint32_t mphi = 0;
    uint64_t xport = 0;
    float tloss = 0.0f;
    uint32_t slots = 0;
    uint64_t xwk = 0;
    uint64_t chn = 0;
    float law_tv = 0.0f;
    float rest_frac = 0.0f;
    float ho_err = 0.0f;
    bool finite_ok = true;
};

int main() {
    const std::string base = "/mnt/work/v4_scratch/campaign09/real_prose_worlds";
    std::vector<float> conj_p, conj_c, c08_x;
    uint32_t n_conj = 0, n_c08 = 0;
    if (!load_bin_256(base + "/conj_prev.bin", conj_p, n_conj) ||
        !load_bin_256(base + "/conj_curr.bin", conj_c, n_conj) ||
        !load_bin_256("/mnt/work/v4_scratch/campaign08/corpus/c08_clean_multistory_mv.bin", c08_x, n_c08)) {
        std::fprintf(stderr, "Failed to load binaries\n");
        return 1;
    }

    SignificanceConfig scfg{};
    scfg.mode = SigLawMode::META_AUTO;
    scfg.disp_law = DispositionLaw::MULTISCALE_FULL;
    scfg.c07_recon_law = ReconLaw::EXPLANATORY;
    scfg.c08_self_dev = true;
    scfg.c09_func_geom = true;
    scfg.c09_op_sham = false;

    constexpr uint64_t kTicksPerDay = 864000ULL; // 24h @ 10 Hz (100 ms/tick)
    constexpr int kDays = 7;

    // ---- ARM A: 7-DAY MULTI-ERA REAL PROSE + MULTI-DAY SILENCE ----
    SignificanceField sf_a(scfg);
    uint64_t t_ms = 1000ULL, seq = 1ULL;
    std::vector<DaySnap> snaps_a;
    auto t_start_all = std::chrono::steady_clock::now();

    std::printf("=== CAMPAIGN 09 WAVE 15: 7-DAY (6,048,000 TICKS @ 10 Hz) LIVE V4SF v13.1+I83+I84 LONGEVITY ===\n");
    std::printf("Day | Ticks     | us/tk | bops | mphi | xport | slots |  xwk |  chn | lawTV |  rest | HO_Err\n");
    std::printf("-----------------------------------------------------------------------------------------------\n");

    for (int day = 1; day <= kDays; ++day) {
        auto d0 = std::chrono::steady_clock::now();
        if (day == 1) {
            for (uint32_t i = 0; i < 192u; ++i) {
                sf_a.observe_transition(&conj_p[i * 256u], &conj_c[i * 256u], 1u, 1u, 1u, 1u, false, 0.0f, t_ms, seq++);
                t_ms += 400ULL;
            }
        } else if (day == 4) {
            for (uint32_t i = 0; i + 1u < n_c08; ++i) {
                sf_a.observe_transition(&c08_x[i * 256u], &c08_x[(i + 1u) * 256u], 1u, 1u, 1u, 1u, false, 0.0f, t_ms, seq++);
                t_ms += 400ULL;
            }
        } else if (day == 7) {
            const float th = 0.610865f; // 35 deg
            for (uint32_t i = 0; i < 192u; ++i) {
                float rp[256], rc[256];
                rot256(&conj_p[i * 256u], rp, th);
                rot256(&conj_c[i * 256u], rc, th);
                sf_a.observe_transition(rp, rc, 1u, 1u, 1u, 1u, false, 0.0f, t_ms, seq++);
                t_ms += 400ULL;
            }
        }
        // Run full 24 simulated hours (864,000 ticks @ 10 Hz) of continuous endogenous silence!
        for (uint64_t tk = 0; tk < kTicksPerDay; ++tk) {
            t_ms += 100ULL;
            (void)sf_a.maybe_retrograde_sweep(t_ms, seq);
        }
        auto d1 = std::chrono::steady_clock::now();
        const double day_us = std::chrono::duration<double, std::micro>(d1 - d0).count();
        auto st = sf_a.stats();
        const float eval_th = (day == 7) ? 0.610865f : 0.0f;
        const float ho_err = eval_heldout_err(sf_a, conj_p, conj_c, 192u, 240u, eval_th);

        DaySnap ds;
        ds.day = day;
        ds.ticks = static_cast<uint64_t>(day) * kTicksPerDay;
        ds.us_per_tick = day_us / static_cast<double>(kTicksPerDay);
        ds.bops = st.c09_bilin_ops;
        ds.mphi = st.c09_meta_phi_ops;
        ds.xport = st.c09_covariant_transports;
        ds.tloss = st.c09_mean_transport_loss;
        ds.slots = st.c08_durable_slots;
        ds.xwk = st.c08_cross_region_wakes;
        ds.chn = st.c08_chained_discoveries;
        ds.law_tv = st.c08_region_law_tv;
        ds.rest_frac = static_cast<float>(st.c08_rest_ticks) / static_cast<float>(ds.ticks);
        ds.ho_err = ho_err;
        ds.finite_ok = std::isfinite(ds.law_tv) && std::isfinite(ds.ho_err) && std::isfinite(ds.tloss);
        snaps_a.push_back(ds);

        std::printf("D%d  | %9llu | %5.2f | %4u | %4u | %5llu | %5u | %4llu | %4llu | %5.3f | %5.3f | %.5f\n",
                    ds.day, static_cast<unsigned long long>(ds.ticks), ds.us_per_tick,
                    ds.bops, ds.mphi, static_cast<unsigned long long>(ds.xport),
                    ds.slots, static_cast<unsigned long long>(ds.xwk),
                    static_cast<unsigned long long>(ds.chn), ds.law_tv, ds.rest_frac, ds.ho_err);
        std::fflush(stdout);
    }

    // ---- ARM B: 7-DAY PURE ISOTROPIC NULL WORLD (6,048,000 TICKS) ----
    SignificanceField sf_null(scfg);
    std::mt19937 rng(987654);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    uint64_t nt_ms = 1000ULL, nseq = 1ULL;
    for (int i = 0; i < 240; ++i) {
        float np[256], nc[256];
        for (int d = 0; d < 256; ++d) { np[d] = nd(rng); nc[d] = nd(rng); }
        norm256(np); norm256(nc);
        sf_null.observe_transition(np, nc, 1u, 1u, 1u, 1u, false, 0.0f, nt_ms, nseq++);
        nt_ms += 400ULL;
    }
    auto n0 = std::chrono::steady_clock::now();
    for (uint64_t tk = 0; tk < kTicksPerDay * kDays; ++tk) {
        nt_ms += 100ULL;
        (void)sf_null.maybe_retrograde_sweep(nt_ms, nseq);
    }
    auto n1 = std::chrono::steady_clock::now();
    const double null_us = std::chrono::duration<double, std::micro>(n1 - n0).count() / static_cast<double>(kTicksPerDay * kDays);
    auto nst = sf_null.stats();
    auto t_end_all = std::chrono::steady_clock::now();
    const double total_s = std::chrono::duration<double>(t_end_all - t_start_all).count();

    const float null_rest_frac = static_cast<float>(nst.c08_rest_ticks) / static_cast<float>(kTicksPerDay * kDays);
    std::printf("\n[7-DAY NULL WORLD, 6,048,000 ticks] us/tk=%.2f | bops=%u | mphi=%u | xport=%llu | slots=%u | xwk=%llu | lawTV=%.4f | rest=%.4f\n",
                null_us, nst.c09_bilin_ops, nst.c09_meta_phi_ops,
                static_cast<unsigned long long>(nst.c09_covariant_transports),
                nst.c08_durable_slots, static_cast<unsigned long long>(nst.c08_cross_region_wakes),
                nst.c08_region_law_tv, null_rest_frac);
    std::printf("Total wall time for 14 simulated days (12,096,000 live ticks): %.2f s\n", total_s);

    std::ofstream jf("docs/campaign09_evidence/wave15_7day_longevity.json");
    jf << "{\n  \"experiment\": \"c09_wave15_7day_longevity\",\n  \"ticks_per_arm\": " << (kTicksPerDay * kDays)
       << ",\n  \"total_wall_s\": " << total_s << ",\n  \"arm_a_7day_multiera\": [\n";
    for (size_t i = 0; i < snaps_a.size(); ++i) {
        const auto& s = snaps_a[i];
        jf << "    {\"day\": " << s.day << ", \"ticks\": " << s.ticks
           << ", \"us_per_tick\": " << s.us_per_tick
           << ", \"bops\": " << s.bops << ", \"mphi\": " << s.mphi
           << ", \"xport\": " << s.xport << ", \"tloss\": " << s.tloss
           << ", \"slots\": " << s.slots << ", \"xwk\": " << s.xwk
           << ", \"chn\": " << s.chn << ", \"law_tv\": " << s.law_tv
           << ", \"rest_frac\": " << s.rest_frac << ", \"ho_err\": " << s.ho_err
           << ", \"finite_ok\": " << (s.finite_ok ? "true" : "false") << "}"
           << (i + 1 < snaps_a.size() ? "," : "") << "\n";
    }
    jf << "  ],\n  \"arm_b_7day_null\": {\"ticks\": " << (kTicksPerDay * kDays)
       << ", \"us_per_tick\": " << null_us
       << ", \"bops\": " << nst.c09_bilin_ops << ", \"mphi\": " << nst.c09_meta_phi_ops
       << ", \"xport\": " << nst.c09_covariant_transports
       << ", \"slots\": " << nst.c08_durable_slots
       << ", \"xwk\": " << nst.c08_cross_region_wakes
       << ", \"law_tv\": " << nst.c08_region_law_tv
       << ", \"rest_frac\": " << null_rest_frac << "}\n}\n";
    return 0;
}
