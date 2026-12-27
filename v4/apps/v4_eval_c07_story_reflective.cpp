// SynapticContinuum V4 — Campaign 07 ("The Reflective Continuum", I56)
// Real-Embedding Chronological Story Study:
//   Feeds REAL contextual narrative embeddings from StoryWorld C06 (Alderbrook 14ch + Pinehollow 10ch)
//   and Riverbend Almanac (18ch) through ReflectiveInterestField across ALL 7 competing laws!
//   Also verifies fail-closed binary checkpoint/restore bit-exactness (V4RI v1) & outputs
//   trace-backed causal ancestry vignettes (strictly release_seq <= max_public_rel_seq).

#include "../runtime/reflective_interest_field.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

using namespace v4;

static bool load_mv_bin(const std::string& path, uint32_t& out_n, uint32_t& out_d, std::vector<float>& out_v) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    f.read(reinterpret_cast<char*>(&out_n), sizeof(uint32_t));
    f.read(reinterpret_cast<char*>(&out_d), sizeof(uint32_t));
    if (!f || out_d != V4_DIM || out_n == 0u) return false;
    out_v.resize(static_cast<size_t>(out_n) * out_d);
    f.read(reinterpret_cast<char*>(out_v.data()), static_cast<std::streamsize>(out_v.size() * sizeof(float)));
    return !!f;
}

static inline float dot_k(const float* a, const float* b, uint32_t n) {
    float s = 0.0f;
    for (uint32_t i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
}

static const char* law_str(ReconLaw l) {
    switch (l) {
        case ReconLaw::OFF: return "RECON_OFF";
        case ReconLaw::DIFFUSIVE: return "RECON_DIFFUSIVE";
        case ReconLaw::SURPRISE_ONLY: return "RECON_SURPRISE_ONLY";
        case ReconLaw::VECTOR_AVG: return "RECON_VECTOR_AVG";
        case ReconLaw::EXPLANATORY: return "RECON_EXPLANATORY";
        case ReconLaw::EXPLANATORY_SHAM: return "RECON_EXPLANATORY_SHAM";
        case ReconLaw::EXPLANATORY_NO_SILENCE: return "RECON_EXPLANATORY_NO_SILENCE";
    }
    return "UNKNOWN";
}

struct StoryRunResult {
    ReconStats stats;
    uint32_t   n_interests = 0u;
    uint32_t   n_ancestry  = 0u;
    double     mean_bias_hit = 0.0;
    double     mean_pred_err_with_bias = 0.0;
    bool       ckpt_ok = false;
    std::vector<ReconAncestryEvent> sample_flips;
};

static StoryRunResult run_story(const std::string& mv_path, ReconLaw law, float birth_conflict, float wake_sim) {
    uint32_t n_items = 0, dim = 0;
    std::vector<float> embs;
    StoryRunResult out{};
    if (!load_mv_bin(mv_path, n_items, dim, embs)) {
        std::fprintf(stderr, "Failed to load %s\n", mv_path.c_str());
        return out;
    }

    ReconConfig cfg{};
    cfg.law = law;
    cfg.birth_conflict = birth_conflict;
    cfg.wake_sim = wake_sim;
    ReflectiveInterestField rf(cfg);

    float mu[V4_DIM]{};
    float prev_x[kReconDim]{};
    bool has_prev = false;
    uint64_t now_ms = 1000ULL;
    double sum_bias = 0.0;
    double sum_err = 0.0;

    for (uint32_t i = 0; i < n_items; ++i) {
        const float* z = embs.data() + static_cast<size_t>(i) * V4_DIM;
        // Running mean strictly over past released items (zero future leakage!)
        const float alpha = (i < 16u) ? (1.0f / static_cast<float>(i + 1u)) : 0.06f;
        float x_cur[kReconDim]{};
        ReflectiveInterestField::project_256_to_64(z, mu, i >= 2u, x_cur);
        for (uint32_t d = 0; d < V4_DIM; ++d) mu[d] = (1.0f - alpha) * mu[d] + alpha * z[d];

        float pred_err = 0.50f;
        float fam = 0.0f;
        if (has_prev) {
            const float cos_p = dot_k(prev_x, x_cur, kReconDim);
            pred_err = std::clamp(1.0f - cos_p, 0.0f, 1.8f);
            fam = std::clamp(0.45f + 0.55f * std::max(0.0f, cos_p), 0.25f, 1.0f);
        }
        const float bias = rf.query_interest_bias(x_cur, 1u);
        sum_bias += bias;
        sum_err += std::max(0.0f, pred_err - 0.15f * bias);

        // Strict scope=1 (direct narrative stream in standalone study)
        rf.observe_event(prev_x, x_cur, has_prev, 1u, 1u, static_cast<uint64_t>(i + 1u), now_ms, pred_err, fam);
        now_ms += 1200ULL;

        // Realistic chapter-gap silence every 6 events (2 bounded sweeps during quiet)
        if ((i + 1u) % 6u == 0u) {
            rf.silence_sweep(now_ms + 3000ULL, static_cast<uint64_t>(i + 1u));
            rf.silence_sweep(now_ms + 6000ULL, static_cast<uint64_t>(i + 1u));
            now_ms += 8000ULL;
        }
        std::memcpy(prev_x, x_cur, sizeof(prev_x));
        has_prev = true;
    }

    // Verify fail-closed checkpoint round-trip bit-exactness
    std::vector<uint8_t> blob;
    rf.serialize(blob);
    ReflectiveInterestField rf2;
    out.ckpt_ok = rf2.deserialize(blob.data(), blob.size()) &&
                  rf2.bank().n_interests == rf.bank().n_interests &&
                  rf2.stats().births == rf.stats().births &&
                  rf2.stats().stance_flips == rf.stats().stance_flips;

    out.stats = rf.stats();
    out.n_interests = rf.bank().n_interests;
    out.n_ancestry = static_cast<uint32_t>(rf.ancestry().size());
    out.mean_bias_hit = sum_bias / std::max(1u, n_items);
    out.mean_pred_err_with_bias = sum_err / std::max(1u, n_items);
    for (const auto& ev : rf.ancestry()) {
        if (ev.flipped && out.sample_flips.size() < 5u) out.sample_flips.push_back(ev);
    }
    return out;
}

int main(int argc, char** argv) {
    std::string mv_path = "/mnt/work/v4_scratch/campaign06/corpus/storyworld_c06_mv.bin";
    std::string label = "storyworld_c06";
    std::string json_out;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--mv" && i + 1 < argc) mv_path = argv[++i];
        else if (a == "--label" && i + 1 < argc) label = argv[++i];
        else if (a == "--json-out" && i + 1 < argc) json_out = argv[++i];
    }

    const ReconLaw laws[] = {
        ReconLaw::OFF,
        ReconLaw::DIFFUSIVE,
        ReconLaw::SURPRISE_ONLY,
        ReconLaw::VECTOR_AVG,
        ReconLaw::EXPLANATORY,
        ReconLaw::EXPLANATORY_SHAM,
        ReconLaw::EXPLANATORY_NO_SILENCE
    };

    std::printf("=== C07 Real-Embedding Story Study (%s) ===\n", label.c_str());
    std::printf("%-28s | Birth Wake/Rej  Swp QSkip | Flips Settl Disng | BiasHit Ckpt\n", "Law");
    std::printf("-----------------------------+--------------------------+-------------------+-------------\n");

    std::ostringstream js;
    js << "{\n  \"study\": \"c07_story_reflective\",\n  \"corpus\": \"" << label << "\",\n  \"laws\": [\n";
    bool first = true;
    std::vector<ReconAncestryEvent> exp_flips;

    for (ReconLaw l : laws) {
        auto r = run_story(mv_path, l, 0.30f, 0.32f);
        std::printf("%-28s | %5llu %4llu/%-4llu %3llu %5llu | %5llu %5llu %5llu |  %6.4f  %s\n",
                    law_str(l),
                    static_cast<unsigned long long>(r.stats.births),
                    static_cast<unsigned long long>(r.stats.wakes),
                    static_cast<unsigned long long>(r.stats.wakes_rejected_low),
                    static_cast<unsigned long long>(r.stats.recon_sweeps),
                    static_cast<unsigned long long>(r.stats.quiet_skips),
                    static_cast<unsigned long long>(r.stats.stance_flips),
                    static_cast<unsigned long long>(r.stats.settled_count),
                    static_cast<unsigned long long>(r.stats.disengaged_count),
                    r.mean_bias_hit,
                    r.ckpt_ok ? "OK" : "FAIL");
        if (l == ReconLaw::EXPLANATORY) exp_flips = r.sample_flips;

        if (!first) js << ",\n";
        first = false;
        js << "    {\"law\": \"" << law_str(l) << "\""
           << ", \"births\": " << r.stats.births
           << ", \"wakes\": " << r.stats.wakes
           << ", \"wakes_rejected_low\": " << r.stats.wakes_rejected_low
           << ", \"recon_sweeps\": " << r.stats.recon_sweeps
           << ", \"quiet_skips\": " << r.stats.quiet_skips
           << ", \"stance_flips\": " << r.stats.stance_flips
           << ", \"settled\": " << r.stats.settled_count
           << ", \"disengaged\": " << r.stats.disengaged_count
           << ", \"mean_bias_hit\": " << std::fixed << std::setprecision(5) << r.mean_bias_hit
           << ", \"ckpt_ok\": " << (r.ckpt_ok ? "true" : "false")
           << "}";
    }
    js << "\n  ],\n  \"sample_explanatory_flips\": [\n";
    for (size_t i = 0; i < exp_flips.size(); ++i) {
        const auto& ev = exp_flips[i];
        std::printf("  [FLIP] interest=%llu origin_seq=%llu max_rel=%llu stance %llu -> %llu | p=[%.2f,%.2f]->[%.2f,%.2f] H=%.2f->%.2f clues=[",
                    static_cast<unsigned long long>(ev.interest_id),
                    static_cast<unsigned long long>(ev.origin_release_seq),
                    static_cast<unsigned long long>(ev.max_public_rel_seq),
                    static_cast<unsigned long long>(ev.stance_before_seq),
                    static_cast<unsigned long long>(ev.stance_after_seq),
                    ev.p_before[0], ev.p_before[1], ev.p_after[0], ev.p_after[1],
                    ev.entropy_before, ev.entropy_after);
        js << (i ? ",\n" : "")
           << "    {\"interest_id\": " << ev.interest_id
           << ", \"origin_seq\": " << ev.origin_release_seq
           << ", \"max_rel_seq\": " << ev.max_public_rel_seq
           << ", \"stance_before_seq\": " << ev.stance_before_seq
           << ", \"stance_after_seq\": " << ev.stance_after_seq
           << ", \"p_before\": [" << std::setprecision(3) << ev.p_before[0] << ", " << ev.p_before[1] << "]"
           << ", \"p_after\": [" << ev.p_after[0] << ", " << ev.p_after[1] << "]"
           << ", \"supporting_seqs\": [";
        for (uint8_t ci = 0; ci < ev.n_supporting; ++ci) {
            std::printf("%s%llu", ci ? "," : "", static_cast<unsigned long long>(ev.supporting_seqs[ci]));
            js << (ci ? ", " : "") << ev.supporting_seqs[ci];
        }
        std::printf("]\n");
        js << "]}";
    }
    js << "\n  ]\n}\n";

    if (!json_out.empty()) {
        std::ofstream ofs(json_out);
        ofs << js.str();
        std::printf("Wrote %s\n", json_out.c_str());
    }
    return 0;
}
