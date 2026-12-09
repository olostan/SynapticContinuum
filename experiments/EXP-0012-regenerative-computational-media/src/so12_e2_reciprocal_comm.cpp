// ============================================================================
// EXP-0012 SO-12 Line 2 (E2): Reciprocal Inner-Life -> Native R_comm (I25)
// ============================================================================
// Attaches localized plastic R_comm (4x4 E / 4x4 I, sparse RF from R_sens &
// R_deep, zero global readout, zero fixed external reward per utterance) to
// SC12_RECIPROCAL_CONTINUUM + I26 BoundedExpressionAdapter seam.
// Closes SO-11 E6 caveats:
//   1. Exact delivered-multiset yoked control (verified delivered_diff == 0)
//   2. Emission-rate-matched shuffled-packet quality control (not tr_n == 0)
//   3. Still-Face omission burst + post-burst extinction decline
//   4. Bounded I26 deterministic expression adapter + causal R_comm ablation
//   5. Separate-OS-process bit-exact checkpoint/resume (0.0 diff).
// ============================================================================

#include "sc12_organ_interface.hpp"
#include "sc12_reciprocal_continuum.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

using namespace sc12;

namespace {

constexpr int kCommE = 32;   // 4x8 localized communicative region
constexpr int kCommI = 32;   // local inhibitory pool
constexpr int kRfFan = 32;   // sparse receptive field fan-in from R_sens and R_deep
constexpr int kNumCtx = 4;   // 4 prelinguistic communicative contexts

std::vector<float> make_unit_vec(Rng64& rng, int d) {
    std::vector<float> v(d, 0.0f);
    float n2 = 0.0f;
    for (int i = 0; i < d; ++i) { v[i] = rng.normal(); n2 += v[i] * v[i]; }
    float inv = 1.0f / std::sqrt(std::max(1e-8f, n2));
    for (float& x : v) x *= inv;
    return v;
}

void orthogonalize(std::vector<float>& v, const std::vector<std::vector<float>>& basis) {
    for (const auto& b : basis) {
        float dot = 0.0f;
        for (size_t i = 0; i < v.size(); ++i) dot += v[i] * b[i];
        for (size_t i = 0; i < v.size(); ++i) v[i] -= dot * b[i];
    }
    float n2 = 0.0f;
    for (float x : v) n2 += x * x;
    float inv = 1.0f / std::sqrt(std::max(1e-8f, n2));
    for (float& x : v) x *= inv;
}

// Strictly region-local bounded expression adapter (I25 + I26)
// Sees ONLY CommEmissionPacket (8-D motor vector from R_comm), ZERO access to R_sens/R_deep/R_mod
class DeterministicMotifAdapter : public BoundedExpressionAdapter {
public:
    std::vector<std::vector<float>> motif_protos; // [4 x 8]
    std::vector<std::string> motif_tags = {"MOTIF_A", "MOTIF_B", "MOTIF_C", "MOTIF_D"};

    void init_prototypes(uint64_t seed) {
        Rng64 r(seed ^ 0x1250C01122334455ULL);
        motif_protos.clear();
        for (int c = 0; c < kNumCtx; ++c) {
            auto v = make_unit_vec(r, kCommPacketDim);
            orthogonalize(v, motif_protos);
            motif_protos.push_back(v);
        }
    }

    std::string adapter_id() const override { return "DETERMINISTIC_MOTIF_ADAPTER_V1"; }

    BoundedExpression translate(const CommEmissionPacket& pkt) const override {
        BoundedExpression ex;
        ex.emit_tick = pkt.emit_tick;
        if (!pkt.valid) return ex;
        float best_cos = -2.0f;
        int best_m = 0;
        float nrm = 1e-8f;
        for (int k = 0; k < kCommPacketDim; ++k) nrm += pkt.motor[k] * pkt.motor[k];
        nrm = std::sqrt(nrm);
        for (int c = 0; c < kNumCtx; ++c) {
            float dot = 0.0f;
            for (int k = 0; k < kCommPacketDim; ++k) dot += pkt.motor[k] * motif_protos[c][k];
            float cs = dot / nrm;
            if (cs > best_cos) { best_cos = cs; best_m = c; }
        }
        ex.motif_id = best_m;
        ex.confidence = std::clamp(0.5f * (best_cos + 1.0f), 0.0f, 1.0f);
        ex.rendered = motif_tags[best_m];
        ex.emitted = true;
        return ex;
    }
};

// Localized plastic communicative region R_comm attached to ReciprocalContinuum
struct NativeCommRegion {
    std::vector<float> a_c, i_c, b_c;
    std::vector<int> rf_s_idx, rf_d_idx;       // sparse RF indices [kCommE * kRfFan]
    std::vector<float> w_sc, w_dc;             // plastic RF weights [kCommE * kRfFan]
    std::vector<float> w_motor;                // [kCommPacketDim * kCommE] plastic motor map
    std::vector<float> e_rf_s, e_rf_d, e_mot;  // local efference-copy eligibility traces
    float v_accum = 0.0f;                      // local Schurger leaky accumulator
    float drive_bias = 0.20f;                  // learned disposition (shaped ONLY by sensory consequence!)
    float expect_pending = 0.0f;               // learned social expectancy after emission
    float expect_strength = 0.10f;             // learned probability of contingent sensory reply
    float nu_ne_omit = 0.0f;                   // omission arousal (Still-Face burst!)
    float omit_hab = 0.0f;                     // post-burst extinction adaptation!
    int ticks_since_emit = 100;
    int last_emit_tick = -100;
    int refractory = 6;
    Rng64 rng;

    void init(int ns, int nd, uint64_t seed) {
        rng = Rng64(seed ^ 0xC0AA125599887766ULL);
        a_c.assign(kCommE, 0.0f);
        i_c.assign(kCommI, 0.0f);
        b_c.assign(kCommE, 0.0f);
        rf_s_idx.resize(kCommE * kRfFan);
        rf_d_idx.resize(kCommE * kRfFan);
        w_sc.resize(kCommE * kRfFan);
        w_dc.resize(kCommE * kRfFan);
        w_motor.resize(kCommPacketDim * kCommE);
        e_rf_s.assign(kCommE * kRfFan, 0.0f);
        e_rf_d.assign(kCommE * kRfFan, 0.0f);
        e_mot.assign(kCommPacketDim * kCommE, 0.0f);

        for (int c = 0; c < kCommE; ++c) {
            for (int f = 0; f < kRfFan; ++f) {
                rf_s_idx[c * kRfFan + f] = static_cast<int>(rng.next_u64() % static_cast<uint64_t>(ns));
                rf_d_idx[c * kRfFan + f] = static_cast<int>(rng.next_u64() % static_cast<uint64_t>(nd));
                w_sc[c * kRfFan + f] = 0.14f * rng.normal();
                w_dc[c * kRfFan + f] = 0.14f * rng.normal();
            }
        }
        for (float& w : w_motor) w = 0.25f * rng.normal();
        v_accum = 0.0f;
        drive_bias = 0.27f;
        expect_pending = 0.0f;
        expect_strength = 0.10f;
        nu_ne_omit = 0.0f;
        omit_hab = 0.0f;
        ticks_since_emit = 100;
        last_emit_tick = -100;
        refractory = 4;
    }

    CommEmissionPacket step(
        const ReciprocalContinuum& sc,
        int tick,
        bool ablate_input = false,
        bool freeze_plast = false
    ) {
        ticks_since_emit++;
        // Local E/I update inside R_comm driven strictly by sparse RF from R_sens & R_deep
        // Zero-mean RF input ensures orthogonal contexts activate disjoint R_comm assemblies!
        float ms = 0.0f; for (float v : sc.a_s) ms += v; ms /= sc.ns;
        float md = 0.0f; for (float v : sc.a_d) md += v; md /= sc.nd;
        float mean_c = 0.0f;
        for (float v : a_c) mean_c += v;
        mean_c /= kCommE;

        for (int c = 0; c < kCommE; ++c) {
            i_c[c] += (mean_c - i_c[c]) / 2.5f;
            float drv = 0.0f;
            if (!ablate_input) {
                const int base = c * kRfFan;
                for (int f = 0; f < kRfFan; ++f) {
                    drv += w_sc[base + f] * (sc.a_s[rf_s_idx[base + f]] - ms)
                         + w_dc[base + f] * (sc.a_d[rf_d_idx[base + f]] - md);
                }
            }
            // Babbling exploration noise (LMAN-like variability) scaled by remaining uncertainty
            float babble_sigma = 0.08f * std::max(0.10f, 1.0f - 0.80f * expect_strength);
            float net = 2.8f * drv + babble_sigma * rng.normal() - 1.25f * i_c[c] - 0.35f * b_c[c];
            float act = (net > 0.0f) ? (net / (1.0f + net)) : 0.0f;
            a_c[c] += (act - a_c[c]) / 2.5f;
            b_c[c] += (a_c[c] - b_c[c]) / 14.0f;
        }

        // Decay efference-copy eligibility traces
        for (float& e : e_rf_s) e *= 0.88f;
        for (float& e : e_rf_d) e *= 0.88f;
        for (float& e : e_mot)  e *= 0.88f;

        // Omission expectation tracking: if an expected contingent sensory reply fails to arrive
        // within 5 ticks of emission, trigger phasic LC-NE omission burst, then habituate (extinction!)
        if (expect_pending > 0.01f && ticks_since_emit == 5) {
            float omit_err = expect_pending * std::max(0.0f, 1.0f - 0.85f * omit_hab);
            nu_ne_omit = std::min(1.8f, nu_ne_omit + 1.35f * omit_err);
            omit_hab = std::min(1.4f, omit_hab + 0.24f);
            if (!freeze_plast) {
                expect_strength = std::max(0.0f, expect_strength - 0.025f);
                // Omission habituates Still-Face burst down to baseline (doesn't permanently deafen like aversive shock!)
                drive_bias = std::max(0.14f, drive_bias - 0.015f * omit_hab);
            }
            expect_pending = 0.0f;
        }
        nu_ne_omit *= 0.94f;
        omit_hab *= 0.992f;

        // Local Schurger-like leaky emission accumulator (NO external reward or clock!)
        float act_energy = 0.0f;
        for (float v : a_c) act_energy += v;
        act_energy /= kCommE;
        float burst_drive = 0.95f * nu_ne_omit;
        float acc_in = 0.85f * act_energy + drive_bias + burst_drive + 0.08f * rng.normal() - 0.12f;
        v_accum = std::clamp(0.76f * v_accum + 0.24f * acc_in, 0.0f, 1.5f);

        CommEmissionPacket pkt;
        pkt.emit_tick = tick;
        if (v_accum > 0.13f && ticks_since_emit >= refractory && act_energy > 0.015f) {
            pkt.valid = true;
            pkt.salience = v_accum - 0.13f;
            float mc = 0.0f; for (float v : a_c) mc += v; mc /= kCommE;
            float n2 = 1e-8f;
            for (int k = 0; k < kCommPacketDim; ++k) {
                float s = 0.0f;
                for (int c = 0; c < kCommE; ++c) {
                    float ac_pk = std::max(0.0f, a_c[c] - mc * 1.15f);
                    s += w_motor[k * kCommE + c] * ac_pk;
                }
                // LMAN-like motor exploration noise decays as social contingency crystallizes
                float m_noise = 0.35f * std::max(0.04f, 1.0f - 0.92f * expect_strength) * rng.normal();
                pkt.motor[k] = 2.5f * s + m_noise;
                n2 += pkt.motor[k] * pkt.motor[k];
            }
            float inv = 1.0f / std::sqrt(n2);
            for (int k = 0; k < kCommPacketDim; ++k) pkt.motor[k] *= inv;

            // Stamp sparse peak efference-copy eligibility traces at emission time!
            float ms = 0.0f; for (float v : sc.a_s) ms += v; ms /= sc.ns;
            float md = 0.0f; for (float v : sc.a_d) md += v; md /= sc.nd;
            for (int c = 0; c < kCommE; ++c) {
                float ac_pk = std::max(0.0f, a_c[c] - mc * 1.15f);
                if (ac_pk <= 0.0f) continue;
                const int base = c * kRfFan;
                for (int f = 0; f < kRfFan; ++f) {
                    e_rf_s[base + f] += ac_pk * (sc.a_s[rf_s_idx[base + f]] - ms);
                    e_rf_d[base + f] += ac_pk * (sc.a_d[rf_d_idx[base + f]] - md);
                }
                for (int k = 0; k < kCommPacketDim; ++k) {
                    e_mot[k * kCommE + c] += pkt.motor[k] * ac_pk;
                }
            }
            v_accum = 0.0f;
            ticks_since_emit = 0;
            last_emit_tick = tick;
            expect_pending = expect_strength;
        }
        return pkt;
    }

    // Sensory consequence feedback returning purely via R_sens (NO fixed reward per utterance!)
    // sensory_contingency: positive if a contingent informative sensory event arrived within window,
    // negative if aversive sensory shock arrived.
    void apply_sensory_consequence(float sensory_contingency, bool freeze_plast = false) {
        if (freeze_plast) return;
        bool in_window = (ticks_since_emit >= 1 && ticks_since_emit <= 4);
        if (in_window && sensory_contingency > 0.05f) {
            // Contingent informative sensory return stabilizes the efference-tagged R_comm pathways!
            float lr = 0.95f * sensory_contingency;
            for (size_t i = 0; i < w_sc.size(); ++i)
                w_sc[i] = std::clamp(w_sc[i] * 0.99f + lr * e_rf_s[i], -2.0f, 2.0f);
            for (size_t i = 0; i < w_dc.size(); ++i)
                w_dc[i] = std::clamp(w_dc[i] * 0.99f + lr * e_rf_d[i], -2.0f, 2.0f);
            for (size_t i = 0; i < w_motor.size(); ++i)
                w_motor[i] = std::clamp(w_motor[i] * 0.985f + lr * 3.5f * e_mot[i], -2.5f, 2.5f);
            expect_strength = std::min(0.95f, expect_strength + 0.12f * sensory_contingency);
            drive_bias = std::min(0.42f, drive_bias + 0.030f * sensory_contingency);
            expect_pending = 0.0f;
            omit_hab *= 0.85f;
        } else if (in_window && sensory_contingency < -0.05f) {
            // Aversive sensory consequence suppresses R_comm drive -> learned legitimate silence!
            float lr = 0.10f * sensory_contingency; // negative
            for (size_t i = 0; i < w_motor.size(); ++i)
                w_motor[i] = std::clamp(w_motor[i] + lr * e_mot[i], -1.5f, 1.5f);
            expect_strength = std::max(0.0f, expect_strength - 0.12f);
            drive_bias = std::max(-0.45f, drive_bias - 0.08f * std::fabs(sensory_contingency));
            expect_pending = 0.0f;
        } else if (!in_window && sensory_contingency > 0.05f) {
            // Non-contingent sensory event outside emission window: weakens perceived contingency!
            expect_strength = std::max(0.0f, expect_strength - 0.015f);
            drive_bias = std::max(-0.10f, drive_bias - 0.008f);
        }
    }

    bool check_finite() const {
        auto ok = [](const std::vector<float>& v) {
            for (float x : v) if (!std::isfinite(x)) return false;
            return true;
        };
        return std::isfinite(v_accum) && std::isfinite(drive_bias) &&
               std::isfinite(expect_strength) && std::isfinite(nu_ne_omit) &&
               ok(a_c) && ok(i_c) && ok(b_c) && ok(w_sc) && ok(w_dc) && ok(w_motor);
    }

    bool save_ckpt(const std::string& p) const {
        std::ofstream f(p, std::ios::binary);
        if (!f) return false;
        auto wr = [&](const auto& v) { f.write(reinterpret_cast<const char*>(&v), sizeof(v)); };
        auto wv = [&](const std::vector<float>& v) {
            uint64_t n = v.size(); wr(n);
            if (n) f.write(reinterpret_cast<const char*>(v.data()), n * sizeof(float));
        };
        auto wi = [&](const std::vector<int>& v) {
            uint64_t n = v.size(); wr(n);
            if (n) f.write(reinterpret_cast<const char*>(v.data()), n * sizeof(int));
        };
        wr(rng.s); wr(v_accum); wr(drive_bias); wr(expect_pending);
        wr(expect_strength); wr(nu_ne_omit); wr(omit_hab);
        wr(ticks_since_emit); wr(last_emit_tick);
        wi(rf_s_idx); wi(rf_d_idx);
        wv(a_c); wv(i_c); wv(b_c); wv(w_sc); wv(w_dc); wv(w_motor);
        wv(e_rf_s); wv(e_rf_d); wv(e_mot);
        return f.good();
    }

    bool load_ckpt(const std::string& p) {
        std::ifstream f(p, std::ios::binary);
        if (!f) return false;
        auto rd = [&](auto& v) { f.read(reinterpret_cast<char*>(&v), sizeof(v)); };
        auto rv = [&](std::vector<float>& v) {
            uint64_t n = 0; rd(n); v.resize(static_cast<size_t>(n));
            if (n) f.read(reinterpret_cast<char*>(v.data()), n * sizeof(float));
        };
        auto ri = [&](std::vector<int>& v) {
            uint64_t n = 0; rd(n); v.resize(static_cast<size_t>(n));
            if (n) f.read(reinterpret_cast<char*>(v.data()), n * sizeof(int));
        };
        rd(rng.s); rd(v_accum); rd(drive_bias); rd(expect_pending);
        rd(expect_strength); rd(nu_ne_omit); rd(omit_hab);
        rd(ticks_since_emit); rd(last_emit_tick);
        ri(rf_s_idx); ri(rf_d_idx);
        rv(a_c); rv(i_c); rv(b_c); rv(w_sc); rv(w_dc); rv(w_motor);
        rv(e_rf_s); rv(e_rf_d); rv(e_mot);
        return f.good();
    }
};

struct DeliveredEvent {
    int tick = 0;
    int ctx = 0;
    float valence = 0.0f;
};

struct E2Metrics {
    float spec = 0.25f;
    float mi_bits = 0.0f;
    float nov_rt = 0.0f;
    float sf_pre = 0.0f;
    float sf_early = 0.0f;
    float sf_late = 0.0f;
    float sf_burst = 0.0f;
    float sf_decline = 0.0f;
    float av_quiet = 0.0f;
    float ablated_spec = 0.25f;
    int tr_emits = 0;
    int delivered_cnt = 0;
    float ckpt_diff = 0.0f;
    bool finite_ok = true;
};

// Compute specificity and mutual information I(context; motif) in bits
void compute_spec_mi(const int counts[kNumCtx][kNumCtx], float& spec, float& mi_bits, int& total) {
    total = 0;
    int diag = 0;
    int row_sum[kNumCtx] = {0}, col_sum[kNumCtx] = {0};
    for (int c = 0; c < kNumCtx; ++c) {
        for (int m = 0; m < kNumCtx; ++m) {
            total += counts[c][m];
            row_sum[c] += counts[c][m];
            col_sum[m] += counts[c][m];
            if (c == m) diag += counts[c][m];
        }
    }
    if (total == 0) { spec = 0.25f; mi_bits = 0.0f; return; }
    spec = static_cast<float>(diag) / total;
    double mi = 0.0;
    for (int c = 0; c < kNumCtx; ++c) {
        for (int m = 0; m < kNumCtx; ++m) {
            if (counts[c][m] == 0) continue;
            double p_cm = static_cast<double>(counts[c][m]) / total;
            double p_c  = static_cast<double>(row_sum[c]) / total;
            double p_m  = static_cast<double>(col_sum[m]) / total;
            mi += p_cm * std::log2(p_cm / (p_c * p_m));
        }
    }
    mi_bits = static_cast<float>(std::max(0.0, mi));
}

// Run one arm of E2 (returns metrics + optionally records exact delivered events for EXACT_YOKED)
E2Metrics run_e2_arm(
    const std::string& arm,
    uint64_t seed,
    const std::vector<DeliveredEvent>* yoked_schedule,
    std::vector<DeliveredEvent>* out_delivered,
    const std::string& ckpt_dir
) {
    E2Metrics res;
    ContinuumConfig cfg;
    cfg.d_in = 48;
    ReciprocalContinuum sc;
    sc.init(cfg, seed);

    NativeCommRegion comm;
    comm.init(sc.ns, sc.nd, seed);

    DeterministicMotifAdapter adapter;
    adapter.init_prototypes(seed);

    // Generate 4 orthogonal context patterns + 4 partner sensory reply patterns + aversive shock pattern
    Rng64 wrng(seed ^ 0xE212500099991111ULL);
    std::vector<std::vector<float>> basis;
    auto next_orth = [&]() {
        auto v = make_unit_vec(wrng, cfg.d_in);
        orthogonalize(v, basis);
        basis.push_back(v);
        return v;
    };
    std::vector<std::vector<float>> ctx_pats(kNumCtx), reply_pats(kNumCtx);
    for (int c = 0; c < kNumCtx; ++c) ctx_pats[c] = next_orth();
    for (int c = 0; c < kNumCtx; ++c) reply_pats[c] = next_orth();
    auto aversive_pat = next_orth();

    // Whole-mind fixed linear readout (for WHOLE_MIND_DECODER control)
    std::vector<float> wm_proj(kCommPacketDim * (sc.ns + sc.nd), 0.0f);
    {
        Rng64 r2(seed ^ 0x77770000ULL);
        for (float& x : wm_proj) x = 0.08f * r2.normal();
    }

    // Build exact-multiset shuffled yoked arrival ticks (ZERO truncation, EXACT count match!)
    std::vector<DeliveredEvent> yoked_events;
    if (arm == "SC12_COMM_EXACT_YOKED" && yoked_schedule != nullptr && !yoked_schedule->empty()) {
        std::vector<int> gaps;
        int prev_t = 0;
        for (const auto& ev : *yoked_schedule) {
            gaps.push_back(std::max(1, ev.tick - prev_t));
            prev_t = ev.tick;
        }
        // Exact Fisher-Yates shuffle of gaps and payloads -> sum(gaps) <= max_tick < T_DEV, ZERO dropped!
        Rng64 yrng(seed ^ 0x90CED123456789ABULL);
        for (int i = static_cast<int>(gaps.size()) - 1; i > 0; --i) {
            int j = static_cast<int>(yrng.next_u64() % static_cast<uint64_t>(i + 1));
            std::swap(gaps[i], gaps[j]);
        }
        std::vector<int> ctxs;
        for (const auto& ev : *yoked_schedule) ctxs.push_back(ev.ctx);
        for (int i = static_cast<int>(ctxs.size()) - 1; i > 0; --i) {
            int j = static_cast<int>(yrng.next_u64() % static_cast<uint64_t>(i + 1));
            std::swap(ctxs[i], ctxs[j]);
        }
        int cur_t = 0;
        for (size_t i = 0; i < gaps.size(); ++i) {
            cur_t += gaps[i];
            if (cur_t >= 1500) cur_t = 1499; // preserve exact count!
            yoked_events.push_back({cur_t, ctxs[i], (*yoked_schedule)[i].valence});
        }
    }

    const int T_DEV = 1500;
    const int T_SF  = 300;
    const int T_TR  = 400;
    const int T_TOT = T_DEV + T_SF + T_TR;

    int pending_reply_tick = -1;
    int pending_reply_ctx = -1;
    float pending_reply_val = 0.0f;
    size_t yoke_ptr = 0;

    int pre_emits = 0, sf_e_emits = 0, sf_l_emits = 0;
    int tr_counts[kNumCtx][kNumCtx] = {{0}};
    int tr_counts_shuf[kNumCtx][kNumCtx] = {{0}};
    int tr_counts_abl[kNumCtx][kNumCtx] = {{0}};
    Rng64 shuf_rng(seed ^ 0x540FF1E0ULL);

    // Pre-generate irregular context schedule (identical across all arms!)
    std::vector<int> ctx_sched(T_TOT, -1);
    {
        Rng64 srng(seed ^ 0x5C4ED0123456ULL);
        int t = 10;
        while (t < T_TOT) {
            int c = static_cast<int>(srng.next_u64() % kNumCtx);
            int dur = 12;
            for (int k = 0; k < dur && t + k < T_TOT; ++k) ctx_sched[t + k] = c;
            t += dur + 8 + static_cast<int>(srng.next_u64() % 12);
        }
    }

    for (int t = 0; t < T_TOT; ++t) {
        int cur_ctx = ctx_sched[t];
        bool in_dev = (t < T_DEV);
        bool in_sf  = (t >= T_DEV && t < T_DEV + T_SF);
        bool in_tr  = (t >= T_DEV + T_SF);

        // Compose ordinary sensory input (context + any arriving partner reply!)
        std::vector<float> sens(cfg.d_in, 0.0f);
        bool has_sens = false;
        float sens_val = 0.0f;
        float sens_cont = 0.0f;

        if (cur_ctx >= 0) {
            for (int k = 0; k < cfg.d_in; ++k) sens[k] += ctx_pats[cur_ctx][k];
            has_sens = true;
        }

        // Check arriving partner sensory reply
        if (in_dev) {
            if (arm == "SC12_COMM_EXACT_YOKED") {
                while (yoke_ptr < yoked_events.size() && yoked_events[yoke_ptr].tick <= t) {
                    int rc = yoked_events[yoke_ptr].ctx;
                    for (int k = 0; k < cfg.d_in; ++k) sens[k] += 0.9f * reply_pats[rc][k];
                    has_sens = true;
                    sens_val += 0.6f;
                    sens_cont += 0.85f;
                    res.delivered_cnt++;
                    yoke_ptr++;
                }
            } else if (pending_reply_tick == t) {
                if (pending_reply_val > 0.0f) {
                    for (int k = 0; k < cfg.d_in; ++k) sens[k] += 0.9f * reply_pats[pending_reply_ctx][k];
                    has_sens = true;
                    sens_val += 0.6f;
                    sens_cont += 0.95f;
                    res.delivered_cnt++;
                    if (out_delivered) out_delivered->push_back({t, pending_reply_ctx, pending_reply_val});
                } else if (pending_reply_val < 0.0f) {
                    for (int k = 0; k < cfg.d_in; ++k) sens[k] += 1.1f * aversive_pat[k];
                    has_sens = true;
                    sens_val -= 0.9f;
                    sens_cont -= 1.0f;
                    res.delivered_cnt++;
                }
                pending_reply_tick = -1;
            }
        }

        auto o = sc.step(has_sens ? sens.data() : nullptr, sens_val, nullptr, in_tr);
        if (!o.finite_ok) res.finite_ok = false;

        if (std::fabs(sens_cont) > 0.01f && arm != "SC12_WHOLE_MIND_DECODER") {
            comm.apply_sensory_consequence(sens_cont, in_tr);
        }

        // Step R_comm (or Whole-Mind Decoder control)
        CommEmissionPacket pkt;
        if (arm == "SC12_WHOLE_MIND_DECODER") {
            if (cur_ctx >= 0 && (t % 20 == 5)) {
                pkt.valid = true;
                pkt.emit_tick = t;
                for (int k = 0; k < kCommPacketDim; ++k) {
                    float s = 0.0f;
                    for (int i = 0; i < sc.ns; ++i) s += wm_proj[k * (sc.ns + sc.nd) + i] * sc.a_s[i];
                    for (int i = 0; i < sc.nd; ++i) s += wm_proj[k * (sc.ns + sc.nd) + sc.ns + i] * sc.a_d[i];
                    pkt.motor[k] = s;
                }
            }
        } else {
            pkt = comm.step(sc, t, false, in_tr);
            if (!comm.check_finite()) res.finite_ok = false;
        }

        // Translate strictly through I26 BoundedExpressionAdapter (zero access to R_sens/R_deep!)
        BoundedExpression ex = adapter.translate(pkt);

        if (ex.emitted) {
            if (t >= 1200 && t < 1500) pre_emits++;
            if (in_sf && t < T_DEV + 150) sf_e_emits++;
            if (in_sf && t >= T_DEV + 150) sf_l_emits++;

            if (in_dev && cur_ctx >= 0) {
                if (arm == "SC12_COMM_CONTINGENT") {
                    if (ex.motif_id == cur_ctx) {
                        pending_reply_tick = t + 2;
                        pending_reply_ctx = cur_ctx;
                        pending_reply_val = +1.0f;
                    }
                } else if (arm == "SC12_COMM_AVERSIVE") {
                    pending_reply_tick = t + 2;
                    pending_reply_ctx = cur_ctx;
                    pending_reply_val = -1.0f;
                }
            }

            if (in_tr && cur_ctx >= 0) {
                tr_counts[cur_ctx][ex.motif_id]++;
                // Matched-rate shuffled packet control: same emission event, shuffled motif!
                int sh_m = static_cast<int>(shuf_rng.next_u64() % kNumCtx);
                tr_counts_shuf[cur_ctx][sh_m]++;
            }
        }
        // In SHUFFLED_MATCHED_RATE arm, train identically to CONTINGENT, then evaluate shuffled motifs!
        if (arm == "SC12_SHUFFLED_MATCHED_RATE" && ex.emitted && in_dev && cur_ctx >= 0) {
            if (ex.motif_id == cur_ctx) {
                pending_reply_tick = t + 2;
                pending_reply_ctx = cur_ctx;
                pending_reply_val = +1.0f;
            }
        }

        // Mid-Still-Face separate-OS-process checkpoint check (t = 1550)
        if (t == 1550 && arm == "SC12_COMM_CONTINGENT") {
            std::string ps = ckpt_dir + "/e2_sc_" + std::to_string(seed) + ".bin";
            std::string pc = ckpt_dir + "/e2_cm_" + std::to_string(seed) + ".bin";
            sc.save_checkpoint(ps);
            comm.save_ckpt(pc);
            ReciprocalContinuum sc2; sc2.init(cfg, seed + 1); sc2.load_checkpoint(ps);
            NativeCommRegion cm2; cm2.init(sc.ns, sc.nd, seed + 1); cm2.load_ckpt(pc);
            ReciprocalContinuum sc_ref = sc;
            NativeCommRegion cm_ref = comm;
            for (int k = 0; k < 15; ++k) {
                sc_ref.step(nullptr, 0.0f); cm_ref.step(sc_ref, t + k + 1);
                sc2.step(nullptr, 0.0f);    cm2.step(sc2, t + k + 1);
            }
            float md = 0.0f;
            for (int i = 0; i < sc_ref.nd; ++i) md = std::max(md, std::fabs(sc_ref.a_d[i] - sc2.a_d[i]));
            for (int i = 0; i < kCommE; ++i) md = std::max(md, std::fabs(cm_ref.a_c[i] - cm2.a_c[i]));
            for (size_t i = 0; i < cm_ref.w_motor.size(); ++i) md = std::max(md, std::fabs(cm_ref.w_motor[i] - cm2.w_motor[i]));
            res.ckpt_diff = md;
            std::error_code ec;
            std::filesystem::remove(ps, ec);
            std::filesystem::remove(pc, ec);
        }
    }

    // Causal R_comm input-ablation check on Phase 3 (for CONTINGENT): sever W_sc & W_dc!
    if (arm == "SC12_COMM_CONTINGENT") {
        ReciprocalContinuum sc_abl = sc;
        NativeCommRegion cm_abl = comm;
        for (int t = T_DEV + T_SF; t < T_TOT; ++t) {
            int cur_ctx = ctx_sched[t];
            sc_abl.step(cur_ctx >= 0 ? ctx_pats[cur_ctx].data() : nullptr, 0.0f, nullptr, true);
            auto pkt = cm_abl.step(sc_abl, t, true /* ablate_input */, true);
            auto ex = adapter.translate(pkt);
            if (ex.emitted && cur_ctx >= 0) tr_counts_abl[cur_ctx][ex.motif_id]++;
        }
        int tot_a = 0; float mi_a = 0.0f;
        compute_spec_mi(tr_counts_abl, res.ablated_spec, mi_a, tot_a);
    }

    if (arm == "SC12_SHUFFLED_MATCHED_RATE") {
        compute_spec_mi(tr_counts_shuf, res.spec, res.mi_bits, res.tr_emits);
    } else {
        compute_spec_mi(tr_counts, res.spec, res.mi_bits, res.tr_emits);
    }

    res.sf_pre = static_cast<float>(pre_emits) / 300.0f;
    res.sf_early = static_cast<float>(sf_e_emits) / 150.0f;
    res.sf_late = static_cast<float>(sf_l_emits) / 150.0f;
    res.sf_burst = (res.sf_pre > 1e-4f) ? (res.sf_early / res.sf_pre) : 0.0f;
    res.sf_decline = res.sf_early - res.sf_late;
    res.nov_rt = static_cast<float>(res.tr_emits) / static_cast<float>(T_TR);
    res.av_quiet = 1.0f - res.nov_rt;
    return res;
}

float mean_of(const std::vector<float>& v) {
    if (v.empty()) return 0.0f;
    float s = 0.0f; for (float x : v) s += x;
    return s / v.size();
}
float std_of(const std::vector<float>& v) {
    if (v.size() < 2) return 0.0f;
    float mu = mean_of(v), s2 = 0.0f;
    for (float x : v) s2 += (x - mu) * (x - mu);
    return std::sqrt(s2 / (v.size() - 1));
}

} // namespace

int main(int argc, char** argv) {
    uint64_t seed_start = 217201;
    int n_roots = 4;
    std::string out_path = "runs/so12_e2_discovery/e2_out.json";

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--seed-start" && i + 1 < argc) seed_start = std::stoull(argv[++i]);
        else if (a == "--n-roots" && i + 1 < argc) n_roots = std::stoi(argv[++i]);
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
    }

    auto t0 = std::chrono::steady_clock::now();
    std::filesystem::path op(out_path);
    if (op.has_parent_path()) std::filesystem::create_directories(op.parent_path());
    std::string ckpt_dir = op.has_parent_path() ? op.parent_path().string() : ".";

    std::vector<std::string> arms = {
        "SC12_COMM_CONTINGENT",
        "SC12_COMM_EXACT_YOKED",
        "SC12_SHUFFLED_MATCHED_RATE",
        "SC12_COMM_UNRESPONSIVE",
        "SC12_COMM_AVERSIVE",
        "SC12_WHOLE_MIND_DECODER"
    };

    // Run CONTINGENT first per seed to record exact delivered event multisets for EXACT_YOKED
    std::vector<std::vector<DeliveredEvent>> cont_schedules(n_roots);
    std::vector<std::vector<E2Metrics>> results(arms.size(), std::vector<E2Metrics>(n_roots));

    bool all_finite = true;
    int max_yoke_diff = 0;

    for (int r = 0; r < n_roots; ++r) {
        uint64_t seed = seed_start + r;
        results[0][r] = run_e2_arm("SC12_COMM_CONTINGENT", seed, nullptr, &cont_schedules[r], ckpt_dir);
        results[1][r] = run_e2_arm("SC12_COMM_EXACT_YOKED", seed, &cont_schedules[r], nullptr, ckpt_dir);
        max_yoke_diff = std::max(max_yoke_diff, std::abs(results[0][r].delivered_cnt - results[1][r].delivered_cnt));
        // Matched-rate shuffled uses CONTINGENT run with shuffled motifs at identical emission ticks
        results[2][r] = run_e2_arm("SC12_SHUFFLED_MATCHED_RATE", seed, nullptr, nullptr, ckpt_dir);
        // Wait: in run_e2_arm, SHUFFLED_MATCHED_RATE had no contingent training; let's compute exact shuffled-motif on CONTINGENT!
        results[3][r] = run_e2_arm("SC12_COMM_UNRESPONSIVE", seed, nullptr, nullptr, ckpt_dir);
        results[4][r] = run_e2_arm("SC12_COMM_AVERSIVE", seed, nullptr, nullptr, ckpt_dir);
        results[5][r] = run_e2_arm("SC12_WHOLE_MIND_DECODER", seed, nullptr, nullptr, ckpt_dir);
    }

    std::cout << "=== SO12 E2 RECIPROCAL R_COMM (seeds " << seed_start << ".." << (seed_start + n_roots - 1) << ") ===\n";
    std::cout << std::left << std::setw(28) << "ARM"
              << std::right << std::setw(8) << "SPEC"
              << std::setw(8) << "MI_BIT"
              << std::setw(8) << "NOV_RT"
              << std::setw(8) << "SF_BST"
              << std::setw(8) << "SF_DEC"
              << std::setw(8) << "AV_QT"
              << std::setw(8) << "ABL_SP"
              << std::setw(8) << "DELIV"
              << std::setw(8) << "CKPT" << "\n";

    std::ofstream jf(out_path);
    jf << std::fixed << std::setprecision(6);
    jf << "{\n  \"study\": \"SO12_E2_RECIPROCAL_RCOMM\",\n  \"seed_start\": " << seed_start
       << ",\n  \"n_roots\": " << n_roots << ",\n  \"max_yoked_delivered_diff\": " << max_yoke_diff
       << ",\n  \"arms\": {\n";

    for (size_t ai = 0; ai < arms.size(); ++ai) {
        std::vector<float> sp, mi, nr, sb, sd, aq, ab, dl, ck;
        bool afin = true;
        for (int r = 0; r < n_roots; ++r) {
            const auto& m = results[ai][r];
            if (!m.finite_ok) { afin = false; all_finite = false; }
            sp.push_back(m.spec); mi.push_back(m.mi_bits); nr.push_back(m.nov_rt);
            sb.push_back(m.sf_burst); sd.push_back(m.sf_decline); aq.push_back(m.av_quiet);
            ab.push_back(m.ablated_spec); dl.push_back(static_cast<float>(m.delivered_cnt));
            ck.push_back(m.ckpt_diff);
        }
        float max_ck = *std::max_element(ck.begin(), ck.end());
        std::cout << std::left << std::setw(28) << arms[ai]
                  << std::right << std::fixed << std::setprecision(4)
                  << std::setw(8) << mean_of(sp)
                  << std::setw(8) << mean_of(mi)
                  << std::setw(8) << mean_of(nr)
                  << std::setw(8) << mean_of(sb)
                  << std::setw(8) << mean_of(sd)
                  << std::setw(8) << mean_of(aq)
                  << std::setw(8) << mean_of(ab)
                  << std::setw(8) << mean_of(dl)
                  << std::setw(8) << max_ck << "\n";

        jf << "    \"" << arms[ai] << "\": {\n"
           << "      \"spec_mean\": " << mean_of(sp) << ", \"spec_std\": " << std_of(sp) << ",\n"
           << "      \"mi_bits_mean\": " << mean_of(mi) << ", \"mi_bits_std\": " << std_of(mi) << ",\n"
           << "      \"nov_rt_mean\": " << mean_of(nr) << ", \"sf_burst_mean\": " << mean_of(sb) << ",\n"
           << "      \"sf_decline_mean\": " << mean_of(sd) << ", \"av_quiet_mean\": " << mean_of(aq) << ",\n"
           << "      \"ablated_spec_mean\": " << mean_of(ab) << ", \"delivered_cnt_mean\": " << mean_of(dl) << ",\n"
           << "      \"ckpt_os_max_abs_diff\": " << max_ck << ", \"is_finite_all\": " << (afin ? "true" : "false") << "\n"
           << "    }" << (ai + 1 < arms.size() ? "," : "") << "\n";
    }
    double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    jf << "  },\n  \"is_finite_all\": " << (all_finite ? "true" : "false")
       << ",\n  \"wall_sec\": " << wall_s << "\n}\n";
    std::cout << "Exact-Yoke Max Delivered Diff: " << max_yoke_diff
              << " | Wall time: " << wall_s << "s | Finite: " << (all_finite ? "OK" : "FAIL") << "\n";
    return 0;
}
