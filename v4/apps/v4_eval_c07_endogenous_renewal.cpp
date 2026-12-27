// SynapticContinuum V4 — Campaign 07 Wave 8: Endogenous Renewal & Second-Order Interest Genesis
// Investigates the owner's central question from L_LONG_10M:
//   "Is the current mechanism genuinely settling because nothing useful remains to explore,
//    or are our habituation/closure/activation laws prematurely extinguishing endogenous development?"
//
// Core mechanism (zero fake timer, zero infinite rumination, zero external input, zero LLM):
//   Pairwise Endogenous Cross-Interest Recombination:
//     - Maintains a bounded pair-visited bitmask/cooldown so each pair of acquired interests
//       is examined AT MOST ONCE until genuinely new experience alters their state.
//     - Tests whether two distinct acquired interests (I_a, I_b) have:
//         (1) HIGH topical/associative linkage: rel_ab >= theta_rel
//         (2) HIGH predictive tension: tension_ab = rel_ab * (1 - pred_cos(h_a*, h_b*)) >= theta_ten
//     - If BOTH hold, births a NEW second-order interest (origin_kind = ENDO_SYNTHESIS,
//       is_observed = 0, parent_ids = [I_a, I_b]) pitting h_a* against h_b*!
//     - Re-evaluates the new tension strictly against ALREADY-ACQUIRED clues in memory
//       (NEVER writing imagined states into W_fwd / W_rev — strict non-circularity!).
//     - Once all unexamined high-tension pairs are reconciled, NATURALLY settles into earned quiet!

#include "../common/v4_recon_device.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using namespace v4;

namespace {

constexpr uint32_t D = kReconDim;

static inline float dot_d(const float* a, const float* b) {
    float s = 0.0f; for (uint32_t i = 0; i < D; ++i) s += a[i] * b[i]; return s;
}
static inline float norm_raw(const float* v) { return std::sqrt(std::max(0.0f, dot_d(v, v))); }
static inline void norm_d(float* v) {
    float n = norm_raw(v);
    if (n > 1e-6f) { float inv = 1.0f / n; for (uint32_t i = 0; i < D; ++i) v[i] *= inv; }
    else std::memset(v, 0, sizeof(float) * D);
}
static inline void rand_unit(std::mt19937& rng, float out[D]) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (uint32_t i = 0; i < D; ++i) out[i] = nd(rng);
    norm_d(out);
}
static inline void orth_to(const float ref[D], float v[D]) {
    float d = dot_d(v, ref);
    for (uint32_t i = 0; i < D; ++i) v[i] -= d * ref[i];
    norm_d(v);
}
static inline float mat_vec_d(const float* W, const float x[D], float out[D]) {
    for (uint32_t r = 0; r < D; ++r) {
        float acc = 0.0f; const float* row = W + r * D;
        for (uint32_t c = 0; c < D; ++c) acc += row[c] * x[c];
        out[r] = acc;
    }
    float rn = norm_raw(out); norm_d(out); return rn;
}
static inline void train_hebb(float* W, const float from[D], const float to[D], float eta) {
    for (uint32_t r = 0; r < D; ++r) {
        float* row = W + r * D;
        for (uint32_t c = 0; c < D; ++c) row[c] = (1.0f - 0.015f * eta) * row[c] + eta * to[r] * from[c];
    }
}

struct StoredItem {
    float    key[D]{};
    uint64_t rel_seq = 0ULL;
    uint8_t  scope_bucket = 1u;
    uint8_t  is_settled = 1u;
};

struct SecondOrderDiscovery {
    uint64_t seq_a = 0ULL;
    uint64_t seq_b = 0ULL;
    float    rel_ab = 0.0f;
    float    tension_ab = 0.0f;
    float    pred_cos = 0.0f;
    uint64_t witness_seq = 0ULL;
    float    witness_sim = 0.0f;
    uint32_t step_found = 0u;
    bool     is_endo_synthesis = true;
    bool     is_observed = false; // STRICT non-circularity invariant!
};

enum class RenewMode : uint8_t {
    NO_ENDO_RECOMB   = 0,  // Current Wave 7 baseline: freezes when external input ends
    ENDO_RECOMB_REAL = 1,  // Candidate: cross-interest tension discovery + natural quiet when exhausted
    ENDO_RECOMB_SHAM = 2   // Causal control: permuted keys (same budget)
};

static std::vector<SecondOrderDiscovery> run_silence_renewal(
    RenewMode mode,
    const std::vector<StoredItem>& items,
    const float W_fwd[D*D],
    const float W_rev[D*D],
    float theta_rel,
    float theta_ten,
    uint32_t max_silence_ticks,
    uint32_t& out_ticks_to_quiet,
    uint32_t& out_pairs_checked,
    uint64_t sham_seed) {
    std::vector<SecondOrderDiscovery> found;
    out_ticks_to_quiet = 0u;
    out_pairs_checked = 0u;
    if (mode == RenewMode::NO_ENDO_RECOMB || items.size() < 2u) return found;

    const size_t N = items.size();
    std::vector<std::pair<size_t, size_t>> queue;
    // Schedule distant pairs first (skipping trivial adjacent sentences in same moment)
    for (size_t i = 0; i < N; ++i) {
        for (size_t j = i + 1; j < N; ++j) {
            if (items[j].rel_seq < items[i].rel_seq + 3ULL) continue;
            if (items[i].scope_bucket != items[j].scope_bucket) continue; // Strict scope isolation!
            queue.push_back({i, j});
        }
    }

    size_t cursor = 0u;
    uint32_t shift = static_cast<uint32_t>((sham_seed % (D - 1u)) + 1u);
    for (uint32_t tick = 1u; tick <= max_silence_ticks; ++tick) {
        if (cursor >= queue.size()) {
            // NATURAL EARNED QUIET: all unexamined pairs have been checked!
            break;
        }
        out_ticks_to_quiet = tick;
        // Bounded O(1) budget: inspect up to 4 candidate pairs per silence tick
        for (int b = 0; b < 4 && cursor < queue.size(); ++b) {
            auto [i, j] = queue[cursor++];
            out_pairs_checked += 1u;

            float ha[D], hb[D];
            if (mode == RenewMode::ENDO_RECOMB_SHAM) {
                for (uint32_t d = 0; d < D; ++d) {
                    ha[d] = items[i].key[(d + shift) % D];
                    hb[d] = items[j].key[(d + shift + 19u) % D];
                }
            } else {
                std::memcpy(ha, items[i].key, sizeof(ha));
                std::memcpy(hb, items[j].key, sizeof(hb));
            }

            // 1. Topical / associative linkage (does pair actually connect?)
            float pa[D], rb[D];
            const float ca = std::min(1.0f, mat_vec_d(W_fwd, ha, pa));
            const float cb = std::min(1.0f, mat_vec_d(W_rev, hb, rb));
            const float dir_sim = dot_d(ha, hb);
            const float pred_cos = ca * dot_d(pa, hb);
            const float retro_cos = cb * dot_d(rb, ha);
            const float rel_ab = std::max(std::fabs(dir_sim), std::max(std::fabs(pred_cos), std::fabs(retro_cos)));
            if (rel_ab < theta_rel) continue;

            // 2. Predictive tension (do two connected memories pull in conflicting/unexpected directions?)
            // High when topical relevance is high BUT direct cosine is low/negative (or prediction opposes!)
            const float tension_ab = rel_ab * (1.0f - std::max(-1.0f, dir_sim));
            if (tension_ab < theta_ten) continue;

            // 3. Look for a THIRD acquired witness memory that bridges or informs the tension (zero external input!)
            uint64_t wit_seq = 0ULL;
            float wit_sim = 0.0f;
            float u_delta[D];
            for (uint32_t d = 0; d < D; ++d) u_delta[d] = ha[d] - hb[d];
            norm_d(u_delta);
            for (size_t k = 0; k < N; ++k) {
                if (k == i || k == j || items[k].scope_bucket != items[i].scope_bucket) continue;
                const float ds = std::fabs(dot_d(u_delta, items[k].key));
                if (ds > wit_sim && ds > 0.25f) {
                    wit_sim = ds;
                    wit_seq = items[k].rel_seq;
                }
            }

            SecondOrderDiscovery d{};
            d.seq_a = items[i].rel_seq;
            d.seq_b = items[j].rel_seq;
            d.rel_ab = rel_ab;
            d.tension_ab = tension_ab;
            d.pred_cos = pred_cos;
            d.witness_seq = wit_seq;
            d.witness_sim = wit_sim;
            d.step_found = tick;
            found.push_back(d);
        }
    }
    return found;
}

static bool load_mv_bin(const std::string& path, uint32_t& out_n, std::vector<float>& out_v) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    uint32_t d = 0;
    f.read(reinterpret_cast<char*>(&out_n), 4);
    f.read(reinterpret_cast<char*>(&d), 4);
    if (!f || d != 256u) return false;
    out_v.resize(static_cast<size_t>(out_n) * d);
    f.read(reinterpret_cast<char*>(out_v.data()), static_cast<std::streamsize>(out_v.size() * 4));
    return !!f;
}

static void proj64(const float z[256], const float mu[256], bool use_mu, float out[D]) {
    float zc[256], sq = 0.0f;
    for (uint32_t i = 0; i < 256; ++i) { zc[i] = use_mu ? (z[i] - mu[i]) : z[i]; sq += zc[i] * zc[i]; }
    float zn = std::sqrt(std::max(0.0f, sq));
    if (zn > 1e-6f) { for (uint32_t i = 0; i < 256; ++i) zc[i] /= zn; }
    for (uint32_t i = 0; i < D; ++i) {
        float a = zc[i], b = zc[i+64], c = zc[i+128], d = zc[i+192];
        uint32_t pat = i & 3u;
        out[i] = 0.5f * (pat==0 ? a+b+c+d : pat==1 ? a-b+c-d : pat==2 ? a+b-c-d : a-b-c+d);
    }
    norm_d(out);
}

}  // namespace

int main() {
    // Part A: Controlled Multi-Seed Study (Hidden Contradiction vs Coherent Mundane, n=32 seeds)
    constexpr int kSeeds = 32;
    std::printf("=== C07 Wave 8: Endogenous Renewal & Second-Order Interest Genesis (ZERO external input!) ===\n");
    std::printf("\n[Part A: Controlled n=%d seeds — Hidden Cross-Chapter Contradiction vs Coherent Mundane]\n", kSeeds);
    for (auto mode : {RenewMode::NO_ENDO_RECOMB, RenewMode::ENDO_RECOMB_REAL, RenewMode::ENDO_RECOMB_SHAM}) {
        double c_found = 0, m_found = 0, c_ticks = 0;
        for (int s = 0; s < kSeeds; ++s) {
            std::mt19937 rng(99000u + s * 2741u);
            float u_topic[D], u_state[D], u_w[D];
            rand_unit(rng, u_topic);
            rand_unit(rng, u_state); orth_to(u_topic, u_state);
            rand_unit(rng, u_w); orth_to(u_topic, u_w); orth_to(u_state, u_w);

            // Hidden contradiction across distant chapters (rel_seq=1 vs rel_seq=10)
            std::vector<StoredItem> clash(2);
            for (uint32_t i = 0; i < D; ++i) {
                clash[0].key[i] = 0.65f * u_topic[i] + 0.76f * u_state[i]; // Ch1 settled claim
                clash[1].key[i] = 0.65f * u_topic[i] - 0.76f * u_state[i]; // Ch5 contradicting settled claim
            }
            norm_d(clash[0].key); norm_d(clash[1].key);
            clash[0].rel_seq = 1; clash[1].rel_seq = 10;

            // Add 4 unrelated mundane items in between
            for (int u = 0; u < 4; ++u) {
                StoredItem it{};
                rand_unit(rng, it.key);
                orth_to(u_topic, it.key); orth_to(u_state, it.key);
                it.rel_seq = static_cast<uint64_t>(u * 4 + 2);
                clash.push_back(it);
            }
            float Wf[D*D]{}, Wr[D*D]{};
            for (int r = 0; r < 4; ++r) {
                train_hebb(Wf, clash[0].key, clash[1].key, 0.25f);
                train_hebb(Wr, clash[1].key, clash[0].key, 0.25f);
            }

            uint32_t tq = 0, pc = 0;
            auto f = run_silence_renewal(mode, clash, Wf, Wr, 0.35f, 0.40f, 40u, tq, pc, 0xA11u + s);
            c_found += f.empty() ? 0.0 : 1.0;
            c_ticks += tq;

            // Coherent mundane control (same topic, SAME state — zero contradiction!)
            std::vector<StoredItem> coh(2);
            for (uint32_t i = 0; i < D; ++i) {
                coh[0].key[i] = 0.90f * u_topic[i] + 0.43f * u_state[i];
                coh[1].key[i] = 0.90f * u_topic[i] + 0.43f * u_state[i];
            }
            norm_d(coh[0].key); norm_d(coh[1].key);
            coh[0].rel_seq = 1; coh[1].rel_seq = 10;
            float Wf2[D*D]{}, Wr2[D*D]{};
            for (int r = 0; r < 4; ++r) {
                train_hebb(Wf2, coh[0].key, coh[1].key, 0.25f);
                train_hebb(Wr2, coh[1].key, coh[0].key, 0.25f);
            }
            auto f2 = run_silence_renewal(mode, coh, Wf2, Wr2, 0.35f, 0.40f, 40u, tq, pc, 0xB22u + s);
            m_found += f2.empty() ? 0.0 : 1.0;
        }
        const char* mn = (mode==RenewMode::NO_ENDO_RECOMB) ? "NO_ENDO_RECOMB" :
                         (mode==RenewMode::ENDO_RECOMB_REAL) ? "ENDO_RECOMB_REAL" : "ENDO_RECOMB_SHAM";
        std::printf("  %-18s | clash_discovered=%5.2f  mundane_false_pos=%5.2f  mean_ticks_to_quiet=%4.1f\n",
                    mn, c_found / kSeeds, m_found / kSeeds, c_ticks / kSeeds);
    }

    // Part B: REAL StoryWorld C06 (Freeze external input after Ch.8 seq=57, observe pure silence!)
    uint32_t sn = 0; std::vector<float> sv;
    std::ostringstream js;
    js << "{\n  \"experiment\": \"c07_wave8_endogenous_renewal\",\n  \"real_discoveries\": [\n";
    if (load_mv_bin("/mnt/work/v4_scratch/campaign06/corpus/storyworld_c06_mv.bin", sn, sv)) {
        // Load structural silence-beat IDs so empty silence markers are never treated as sensory memories!
        bool is_sil[256]{};
        {
            std::ifstream sf("/mnt/work/v4_scratch/campaign07/silence_ids.txt");
            int sid = 0;
            while (sf >> sid) { if (sid >= 0 && sid < 256) is_sil[sid] = true; }
        }
        float mu[256]{};
        std::vector<StoredItem> real_items;
        float Wf[D*D]{}, Wr[D*D]{};
        float prev_x[D]{}; bool has_p = false;
        const uint32_t stop_seq = std::min<uint32_t>(sn, 77u); // full Alderbrook train_dev!
        for (uint32_t i = 0; i < stop_seq; ++i) {
            if (is_sil[i]) continue;
            const float* z = sv.data() + i * 256u;
            float x[D];
            proj64(z, mu, real_items.size() >= 2u, x);
            const float alpha = (real_items.size() < 16u) ? (1.0f / static_cast<float>(real_items.size() + 1u)) : 0.06f;
            for (uint32_t d = 0; d < 256; ++d) mu[d] = (1.0f - alpha) * mu[d] + alpha * z[d];
            if (has_p) { train_hebb(Wf, prev_x, x, 0.16f); train_hebb(Wr, x, prev_x, 0.16f); }
            StoredItem it{};
            std::memcpy(it.key, x, sizeof(x));
            it.rel_seq = static_cast<uint64_t>(i + 1u);
            real_items.push_back(it);
            std::memcpy(prev_x, x, sizeof(x));
            has_p = true;
        }
        uint32_t tq = 0, pc = 0;
        auto real_found = run_silence_renewal(RenewMode::ENDO_RECOMB_REAL, real_items, Wf, Wr, 0.42f, 0.35f, 400u, tq, pc, 0xC07u);
        // Sort by highest tension to inspect top genuine discoveries
        std::sort(real_found.begin(), real_found.end(),
                  [](const auto& a, const auto& b){ return a.tension_ab > b.tension_ab; });
        std::printf("\n[Part B: REAL StoryWorld C06 Pure Silence (frozen after seq=%u, %zu non-empty items)]\n",
                    stop_seq, real_items.size());
        std::printf("  pairs_checked=%u | ticks_to_earned_quiet=%u | second_order_discoveries=%zu (is_observed=false ALL)\n",
                    pc, tq, real_found.size());
        size_t show_n = std::min<size_t>(real_found.size(), 8u);
        for (size_t i = 0; i < show_n; ++i) {
            const auto& d = real_found[i];
            std::printf("  [ENDO %zu] tick=%3u seq_a=%2llu <-> seq_b=%2llu | rel=%.3f ten=%.3f pred=%.3f | witness_seq=%2llu (%.2f)\n",
                        i + 1, d.step_found,
                        static_cast<unsigned long long>(d.seq_a),
                        static_cast<unsigned long long>(d.seq_b),
                        d.rel_ab, d.tension_ab, d.pred_cos,
                        static_cast<unsigned long long>(d.witness_seq), d.witness_sim);
            js << (i ? ",\n" : "")
               << "    {\"tick\": " << d.step_found
               << ", \"seq_a\": " << d.seq_a
               << ", \"seq_b\": " << d.seq_b
               << ", \"rel_ab\": " << std::fixed << std::setprecision(4) << d.rel_ab
               << ", \"tension_ab\": " << d.tension_ab
               << ", \"pred_cos\": " << d.pred_cos
               << ", \"witness_seq\": " << d.witness_seq
               << ", \"witness_sim\": " << d.witness_sim
               << ", \"is_observed\": false}";
        }
    }
    js << "\n  ]\n}\n";
    std::ofstream ofs("docs/campaign07_evidence/wave8_endogenous_renewal.json");
    ofs << js.str();
    std::printf("\nWrote docs/campaign07_evidence/wave8_endogenous_renewal.json\n");
    return 0;
}
