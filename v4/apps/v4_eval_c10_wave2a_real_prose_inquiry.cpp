// SynapticContinuum V4 — Campaign 10 Wave 2A: Real-Prose Geometric Inquiry & Divergent-History Twins
// Runs LIVE C++ SignificanceField (V4SF v14) on real Qwen3-Embedding-0.6B natural-English prose:
//   - Indiv_A_Pets:   240 transitions of Household Pets & Dogs -> genuine silence -> acquires BilinOps!
//   - Indiv_B_Harbor: 240 transitions of Harbor & Fog/Boats    -> genuine silence -> acquires BilinOps!
//   - Indiv_A_Sham:   identical History A with c09_op_sham=true (equal-compute sham control!)
// All three encounter the EXACT SAME 32 unseen held-out episodes (16 Pet + 16 Harbor) and the
// EXACT SAME 5-view bounded nonlinguistic channel (256D embeddings only, ZERO labels!).
// Measures:
//   1. Divergent-history choice specificity on IDENTICAL observations & channel
//   2. Target-view hit rate & Noisy-TV avoidance
//   3. Prospective outcome margin cos(pred, y_true) - cos(pred, y_foil) vs SILENCE_ONLY,
//      YOKED_PASSIVE_RAND (matched budget), RAW_OBS_QUERY, and SHAM_OP!
//   4. Silence-first internal resolution when earlier clue x_mem is available!

#include "runtime/significance_field.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

namespace {

constexpr uint32_t D256 = v4::V4_DIM;
constexpr uint32_t D64 = 64u;

bool load_bin_256(const std::string& path, std::vector<float>& out, uint32_t& N_out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    uint32_t n = 0, dim = 0;
    f.read(reinterpret_cast<char*>(&n), sizeof(n));
    f.read(reinterpret_cast<char*>(&dim), sizeof(dim));
    if (!f || dim != D256 || n == 0) return false;
    out.resize(static_cast<size_t>(n) * D256);
    f.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(out.size() * sizeof(float)));
    N_out = n;
    return static_cast<bool>(f);
}

float dot256(const float* a, const float* b) {
    float s = 0.0f;
    for (uint32_t d = 0; d < D256; ++d) s += a[d] * b[d];
    return s;
}
void norm256(float* a) {
    float n = std::sqrt(dot256(a, a));
    if (n > 1e-8f) for (uint32_t d = 0; d < D256; ++d) a[d] /= n;
}

// Compute mean-centered 256D cosine between two vectors relative to an individual's own learned mean mu256
float centered_cos256(const float* a, const float* b, const float* mu) {
    float ca[D256]{}, cb[D256]{};
    for (uint32_t d = 0; d < D256; ++d) {
        ca[d] = a[d] - mu[d];
        cb[d] = b[d] - mu[d];
    }
    norm256(ca);
    norm256(cb);
    return dot256(ca, cb);
}

struct TrainedIndiv {
    std::unique_ptr<v4::SignificanceField> sf;
    float mu256[D256]{};
    // Individual's own acquired Stage-1 functional summary (extracted purely from its own training stream!)
    float v_dom_256[4][D256]{};
    float u_eff_256[4][D256]{};
    float sigma[4]{};
    int n_ops = 0;
};

TrainedIndiv train_individual(const std::vector<float>& prev, const std::vector<float>& curr,
                              uint32_t N, bool sham, uint64_t seed) {
    TrainedIndiv ind{};
    v4::SignificanceConfig cfg{};
    cfg.mode = v4::SigLawMode::META_AUTO;
    cfg.c08_self_dev = true;
    cfg.c09_func_geom = true;
    cfg.c09_op_sham = sham;
    cfg.enable_tension_dynamics = true;
    cfg.enable_metaplasticity = true;
    cfg.sham_seed = seed;
    ind.sf = std::make_unique<v4::SignificanceField>(cfg);

    // Track individual's own experienced mean mu256
    for (uint32_t i = 0; i < N; ++i) {
        const float* zp = &prev[i * D256];
        const float* zc = &curr[i * D256];
        for (uint32_t d = 0; d < D256; ++d) ind.mu256[d] += (zp[d] + zc[d]) / (2.0f * N);
        ind.sf->observe_transition(zp, zc, 1u, 1u, 1u, 1u, false, 0.0f, (i + 1ULL) * 250ULL, i + 1ULL);
    }
    // Genuine zero-input silence (300 sweeps = 30s simulated)
    uint64_t t_ms = (N + 1ULL) * 250ULL;
    for (int s = 0; s < 300; ++s) {
        t_ms += 100ULL;
        (void)ind.sf->maybe_retrograde_sweep(t_ms, N);
    }

    // Build individual's own 256D functional summary from its own observed transitions (for sham: random unit vectors!)
    // Zero labels, zero held-out access! Purely centered cross-covariance of its own training experience.
    if (sham) {
        uint64_t st = seed ^ 0x51A1C010ULL;
        auto nxt = [&]() -> float {
            st = st * 6364136223846793005ULL + 1442695040888963407ULL;
            return static_cast<float>(static_cast<int32_t>(st >> 33)) / 1073741824.0f;
        };
        ind.n_ops = 3;
        for (int k = 0; k < 3; ++k) {
            for (uint32_t d = 0; d < D256; ++d) {
                ind.v_dom_256[k][d] = nxt();
                ind.u_eff_256[k][d] = nxt();
            }
            norm256(ind.v_dom_256[k]);
            norm256(ind.u_eff_256[k]);
            ind.sigma[k] = 0.25f;
        }
    } else {
        // Compute top-3 centered SVD modes of cross-covariance M = (1/N) sum (curr - prev) (prev - mu)^T
        std::vector<float> Xc(N * D256), Dc(N * D256);
        float dmu[D256]{};
        for (uint32_t i = 0; i < N; ++i)
            for (uint32_t d = 0; d < D256; ++d) dmu[d] += (curr[i * D256 + d] - prev[i * D256 + d]) / N;
        for (uint32_t i = 0; i < N; ++i) {
            for (uint32_t d = 0; d < D256; ++d) {
                Xc[i * D256 + d] = prev[i * D256 + d] - ind.mu256[d];
                Dc[i * D256 + d] = (curr[i * D256 + d] - prev[i * D256 + d]) - dmu[d];
            }
        }
        // Deflated power iteration directly on Xc, Dc (O(N * D256) per iter — instant!)
        std::vector<float> Dc_work = Dc;
        ind.n_ops = 3;
        for (int k = 0; k < 3; ++k) {
            float v[D256]{}, u[D256]{};
            for (uint32_t d = 0; d < D256; ++d) v[d] = std::sin((d * 7u + k * 13u + 1u) * 0.37f);
            norm256(v);
            float sig = 0.0f;
            for (int it = 0; it < 20; ++it) {
                std::memset(u, 0, sizeof(u));
                for (uint32_t i = 0; i < N; ++i) {
                    float p = dot256(&Xc[i * D256], v) / N;
                    for (uint32_t d = 0; d < D256; ++d) u[d] += p * Dc_work[i * D256 + d];
                }
                sig = std::sqrt(dot256(u, u));
                if (sig < 1e-8f) break;
                norm256(u);
                std::memset(v, 0, sizeof(v));
                for (uint32_t i = 0; i < N; ++i) {
                    float p = dot256(&Dc_work[i * D256], u) / N;
                    for (uint32_t d = 0; d < D256; ++d) v[d] += p * Xc[i * D256 + d];
                }
                norm256(v);
            }
            std::memcpy(ind.v_dom_256[k], v, sizeof(v));
            std::memcpy(ind.u_eff_256[k], u, sizeof(u));
            ind.sigma[k] = sig;
            // Deflate Dc_work
            for (uint32_t i = 0; i < N; ++i) {
                float p = dot256(&Xc[i * D256], v);
                for (uint32_t d = 0; d < D256; ++d) Dc_work[i * D256 + d] -= sig * p * u[d];
            }
        }
    }
    return ind;
}

// Predict continuation from a state vector z_in using live SignificanceField + calibrated acquired functional geometry
void predict_outcome(const TrainedIndiv& ind, const float z_in[D256], float out_pred[D256]) {
    float sf_z[D256]{};
    float sf_str = 0.0f, sf_bias = 0.0f;
    uint64_t wm = 0ULL;
    bool ok = ind.sf->query_interpretation(z_in, 1u, 1u, sf_z, sf_str, sf_bias, &wm, false);
    float xc[D256]{};
    for (uint32_t d = 0; d < D256; ++d) xc[d] = z_in[d] - ind.mu256[d];
    float delta[D256]{};
    for (int k = 0; k < ind.n_ops; ++k) {
        float p = dot256(ind.v_dom_256[k], xc);
        // Calibrated step magnitude proportional to acquired singular value sigma[k] (no unit-norm inflation!)
        const float gain = std::min(1.2f, 2.5f * ind.sigma[k]);
        for (uint32_t d = 0; d < D256; ++d) delta[d] += (p * gain) * ind.u_eff_256[k][d];
    }
    for (uint32_t d = 0; d < D256; ++d) {
        float base = ok ? (0.65f * z_in[d] + 0.35f * sf_z[d]) : z_in[d];
        out_pred[d] = base + delta[d];
    }
    norm256(out_pred);
}

// Native geometric inquiry proposal:
// Checks whether x_obs resonates with the individual's own developmental world
// and builds a targeted query from its acquired functional manifold (or sham random unit vector for sham!).
bool propose_geom_query(const TrainedIndiv& ind, const float x_obs[D256], const float* x_mem,
                        bool is_sham, uint64_t& sham_rng, float out_q[D256], float& out_relevance) {
    out_relevance = dot256(x_obs, ind.mu256);
    if (is_sham) {
        for (uint32_t d = 0; d < D256; ++d) {
            sham_rng = sham_rng * 6364136223846793005ULL + 1442695040888963407ULL;
            out_q[d] = static_cast<float>(static_cast<int32_t>(sham_rng >> 33)) / 1073741824.0f;
        }
        norm256(out_q);
        return true;
    }
    if (x_mem != nullptr) {
        float xm_c[D256]{};
        for (uint32_t d = 0; d < D256; ++d) xm_c[d] = x_mem[d] - ind.mu256[d];
        float act0 = std::fabs(dot256(ind.v_dom_256[0], xm_c));
        if (act0 > 0.22f) {
            return false; // Resolved internally in silence!
        }
    }
    for (uint32_t d = 0; d < D256; ++d) {
        out_q[d] = 0.70f * ind.mu256[d] + 0.30f * x_obs[d] + 0.20f * ind.v_dom_256[0][d];
    }
    norm256(out_q);
    return true;
}

// World-side bounded channel view matching: strictly uses raw 256D cosine to the 5 candidate view anchors!
// (Zero knowledge of the individual's private mu256 or history!)
int pick_channel_view(const float q[D256], const float views[5][D256]) {
    int best = 0;
    float best_s = -1e9f;
    for (int v = 0; v < 5; ++v) {
        float s = dot256(q, views[v]);
        if (s > best_s) { best_s = s; best = v; }
    }
    return best;
}

}  // namespace

int main(int argc, char** argv) {
    std::string out_json = (argc > 1) ? argv[1] : "docs/campaign10_evidence/wave2a_real_prose_inquiry.json";
    const std::string dir = "/mnt/work/v4_scratch/campaign10/real_prose_inquiry";

    std::vector<float> a_prev, a_curr, b_prev, b_curr, ep_xobs, ep_xmem, ep_ytrue, ep_yfoil;
    std::vector<float> ep_views[5];
    uint32_t Na = 0, Nb = 0, Nep = 0, tmp = 0;
    if (!load_bin_256(dir + "/hist_a_prev.bin", a_prev, Na) ||
        !load_bin_256(dir + "/hist_a_curr.bin", a_curr, tmp) ||
        !load_bin_256(dir + "/hist_b_prev.bin", b_prev, Nb) ||
        !load_bin_256(dir + "/hist_b_curr.bin", b_curr, tmp) ||
        !load_bin_256(dir + "/ep_xobs.bin", ep_xobs, Nep) ||
        !load_bin_256(dir + "/ep_xmem.bin", ep_xmem, tmp) ||
        !load_bin_256(dir + "/ep_ytrue.bin", ep_ytrue, tmp) ||
        !load_bin_256(dir + "/ep_yfoil.bin", ep_yfoil, tmp)) {
        std::cerr << "ERROR: missing real_prose_inquiry binaries in " << dir << "\n";
        return 1;
    }
    for (int k = 0; k < 5; ++k) {
        if (!load_bin_256(dir + "/ep_view" + std::to_string(k) + ".bin", ep_views[k], tmp)) return 1;
    }

    auto indA = train_individual(a_prev, a_curr, Na, false, 1001ULL);
    auto indB = train_individual(b_prev, b_curr, Nb, false, 1002ULL);
    auto indS = train_individual(a_prev, a_curr, Na, true,  1003ULL);

    auto stA = indA.sf->stats();
    auto stB = indB.sf->stats();
    std::printf("Trained Live V4SF v14 Individuals on Real Qwen3-Embedding-0.6B Prose:\n");
    std::printf("  Indiv_A_Pets:   bops=%u, slots=%u, bs_act=%u\n", stA.c09_bilin_ops, stA.c08_durable_slots, stA.c09_blind_spot_active);
    std::printf("  Indiv_B_Harbor: bops=%u, slots=%u, bs_act=%u\n", stB.c09_bilin_ops, stB.c08_durable_slots, stB.c09_blind_spot_active);

    // Evaluate all 32 unseen episodes (0..15 = Pet domain, 16..31 = Harbor domain)
    double a_pet_hits = 0, b_harbor_hits = 0, twin_diff_view = 0;
    double a_tv_traps = 0, b_tv_traps = 0, raw_tv_traps = 0;
    double a_int_abstain = 0, b_int_abstain = 0;
    double margin_native = 0, margin_silence = 0, margin_yoked_rand = 0, margin_raw_q = 0, margin_sham = 0, margin_int_mem = 0;
    uint64_t rng = 0xC102A999ULL;

    for (uint32_t e = 0; e < Nep; ++e) {
        const float* xobs  = &ep_xobs[e * D256];
        const float* xmem  = &ep_xmem[e * D256];
        const float* ytrue = &ep_ytrue[e * D256];
        const float* yfoil = &ep_yfoil[e * D256];
        float views[5][D256]{};
        for (int k = 0; k < 5; ++k) std::memcpy(views[k], &ep_views[k][e * D256], sizeof(float) * D256);

        const bool is_pet = (e < 16u);
        float qA[D256]{}, qB[D256]{}, qS[D256]{};
        float relA = 0, relB = 0, relS = 0;
        (void)propose_geom_query(indA, xobs, nullptr, false, rng, qA, relA);
        (void)propose_geom_query(indB, xobs, nullptr, false, rng, qB, relB);
        (void)propose_geom_query(indS, xobs, nullptr, true,  rng, qS, relS);

        // Silence-first abstention check when x_mem IS present
        float dummy_q[D256]{}, dummy_r = 0;
        if (is_pet && !propose_geom_query(indA, xobs, xmem, false, rng, dummy_q, dummy_r)) a_int_abstain += 1.0 / 16.0;
        if (!is_pet && !propose_geom_query(indB, xobs, xmem, false, rng, dummy_q, dummy_r)) b_int_abstain += 1.0 / 16.0;

        int vA = pick_channel_view(qA, views);
        int vB = pick_channel_view(qB, views);
        int vS = pick_channel_view(qS, views);
        int vRaw = pick_channel_view(xobs, views);
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        int vRand = static_cast<int>((rng >> 33) % 5ULL);

        if (vA != vB) twin_diff_view += 1.0 / Nep;
        if (vA == 4) a_tv_traps += 1.0 / Nep;
        if (vB == 4) b_tv_traps += 1.0 / Nep;
        if (vRaw == 4) raw_tv_traps += 1.0 / Nep;

        const TrainedIndiv& active = is_pet ? indA : indB;
        int vAct = is_pet ? vA : vB;
        if (is_pet && vA == 0) a_pet_hits += 1.0 / 16.0;
        if (!is_pet && vB == 1) b_harbor_hits += 1.0 / 16.0;

        auto eval_margin = [&](const TrainedIndiv& ind, const float* z_in) {
            float pred[D256]{};
            predict_outcome(ind, z_in, pred);
            return dot256(pred, ytrue) - dot256(pred, yfoil);
        };

        // Blend xobs + returned view (nonlinguistic experience integration!)
        auto blend_and_eval = [&](const TrainedIndiv& ind, int v_idx) {
            float z_comb[D256]{};
            for (uint32_t d = 0; d < D256; ++d) z_comb[d] = 0.35f * xobs[d] + 0.65f * views[v_idx][d];
            norm256(z_comb);
            return eval_margin(ind, z_comb);
        };

        margin_native     += blend_and_eval(active, vAct) / Nep;
        margin_silence    += eval_margin(active, xobs) / Nep;
        margin_yoked_rand += blend_and_eval(active, vRand) / Nep;
        margin_raw_q      += blend_and_eval(active, vRaw) / Nep;
        margin_sham       += blend_and_eval(indS, vS) / Nep;
        {
            float z_mem_comb[D256]{};
            for (uint32_t d = 0; d < D256; ++d) z_mem_comb[d] = 0.35f * xobs[d] + 0.65f * xmem[d];
            norm256(z_mem_comb);
            margin_int_mem += eval_margin(active, z_mem_comb) / Nep;
        }
    }

    std::printf("\n=== Wave 2A: Real Qwen3-Embedding-0.6B Prose Inquiry Results (32 Unseen Episodes) ===\n");
    std::printf("  Indiv_A_Pets   Pet-View Hit Rate:        %.1f%% (TV traps: %.1f%%, Silence-First Abstain: %.1f%%)\n",
                100.0 * a_pet_hits, 100.0 * a_tv_traps, 100.0 * a_int_abstain);
    std::printf("  Indiv_B_Harbor Harbor-View Hit Rate:     %.1f%% (TV traps: %.1f%%, Silence-First Abstain: %.1f%%)\n",
                100.0 * b_harbor_hits, 100.0 * b_tv_traps, 100.0 * b_int_abstain);
    std::printf("  Divergent-History Choice Difference:     %.1f%% (on IDENTICAL x_obs & IDENTICAL 5-view channel!)\n",
                100.0 * twin_diff_view);
    std::printf("  Prospective Outcome Margin [cos(y_true) - cos(y_foil)]:\n");
    std::printf("    NATIVE_GEOM_INQUIRY:   %+.4f\n", margin_native);
    std::printf("    SILENCE_WITH_CLUE:     %+.4f (0 external asks!)\n", margin_int_mem);
    std::printf("    RAW_OBS_QUERY:         %+.4f (TV traps: %.1f%%)\n", margin_raw_q, 100.0 * raw_tv_traps);
    std::printf("    YOKED_PASSIVE_RAND:    %+.4f (matched budget)\n", margin_yoked_rand);
    std::printf("    SILENCE_ONLY_NO_CHAN:  %+.4f\n", margin_silence);
    std::printf("    SHAM_OP_CONTROL:       %+.4f\n", margin_sham);

    std::ofstream jf(out_json);
    if (jf) {
        jf << "{\n  \"experiment\": \"c10_wave2a_real_prose_inquiry\",\n"
           << "  \"n_episodes\": " << Nep << ",\n"
           << "  \"indiv_a_bops\": " << stA.c09_bilin_ops << ",\n"
           << "  \"indiv_b_bops\": " << stB.c09_bilin_ops << ",\n"
           << "  \"indiv_a_pet_hit_rate\": " << a_pet_hits << ",\n"
           << "  \"indiv_b_harbor_hit_rate\": " << b_harbor_hits << ",\n"
           << "  \"divergent_history_choice_diff\": " << twin_diff_view << ",\n"
           << "  \"a_tv_trap_rate\": " << a_tv_traps << ",\n"
           << "  \"b_tv_trap_rate\": " << b_tv_traps << ",\n"
           << "  \"a_silence_first_abstain\": " << a_int_abstain << ",\n"
           << "  \"b_silence_first_abstain\": " << b_int_abstain << ",\n"
           << "  \"margin_native_geom_inquiry\": " << margin_native << ",\n"
           << "  \"margin_silence_with_clue\": " << margin_int_mem << ",\n"
           << "  \"margin_raw_obs_query\": " << margin_raw_q << ",\n"
           << "  \"margin_yoked_passive_rand\": " << margin_yoked_rand << ",\n"
           << "  \"margin_silence_only\": " << margin_silence << ",\n"
           << "  \"margin_sham_op\": " << margin_sham << "\n}\n";
    }
    return 0;
}
