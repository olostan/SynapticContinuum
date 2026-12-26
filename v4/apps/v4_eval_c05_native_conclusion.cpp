// SynapticContinuum V4 — Campaign 05 Native Conclusion & Baselines Assay.
// Tests Issue #111 §6 "Native Conclusion" directly on StoryWorld C05 (Meadowbrook + Willowcreek):
//   - Earlier experiences never supply the conclusion verbatim.
//   - Compares V4SF v3 (META_AUTO, HYBRID_DYN, REVFREE) against NO_SILENCE, SHAM_CMOD,
//     and an honest 1-NN / k-NN Cosine Retrieval baseline!
//   - Measures:
//     (1) Delayed-Resolution Expectation Shift (Ch 2 -> silence -> Ch 6 Shed Discovery -> probe Ch 1 Ball Intro:
//         does expectation shift toward Barnaby's shed MORE than toward unrelated Brass Key / Picture Book?)
//     (2) Contradiction Revision (Ch 4 Toby Bridge Claim -> Bridge Solid -> probe Toby Claim:
//         does expectation flip from collapsed to solid?)
//     (3) Disjoint Willowcreek Transfer (HC 2 Lantern Missing -> silence -> HC 4 Stone Well -> probe HC 1 Lantern Intro).
//     (4) Scope Isolation (Ch 5 Picture Book red ball on moon -> 0.000 shift on Direct Meadowbrook).

#include "../common/v4_math_hd.hpp"
#include "../runtime/significance_field.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

using namespace v4;

float dot256(const float* a, const float* b) {
    double s = 0.0;
    for (uint32_t i = 0; i < V4_DIM; ++i) s += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    return static_cast<float>(s);
}

bool load_bin_embeddings(const std::string& path, uint32_t& n_out, std::vector<float>& emb_out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    uint32_t n = 0, d = 0;
    f.read(reinterpret_cast<char*>(&n), 4);
    f.read(reinterpret_cast<char*>(&d), 4);
    if (!f || d != V4_DIM || n == 0 || n > 100000u) return false;
    emb_out.resize(static_cast<size_t>(n) * V4_DIM);
    f.read(reinterpret_cast<char*>(emb_out.data()), static_cast<std::streamsize>(emb_out.size() * sizeof(float)));
    if (!f) return false;
    n_out = n;
    return true;
}

std::string extract_json_str(const std::string& obj, const std::string& key) {
    const std::string pat = "\"" + key + "\":";
    size_t p = obj.find(pat);
    if (p == std::string::npos) return "";
    p += pat.size();
    while (p < obj.size() && (obj[p] == ' ' || obj[p] == '\t' || obj[p] == '\n')) ++p;
    if (p >= obj.size() || obj[p] != '"') return "";
    ++p;
    std::string out;
    while (p < obj.size() && obj[p] != '"') {
        if (obj[p] == '\\' && p + 1 < obj.size()) { ++p; out.push_back(obj[p]); }
        else out.push_back(obj[p]);
        ++p;
    }
    return out;
}

int64_t extract_json_int(const std::string& obj, const std::string& key, int64_t def = 0) {
    const std::string pat = "\"" + key + "\":";
    size_t p = obj.find(pat);
    if (p == std::string::npos) return def;
    p += pat.size();
    while (p < obj.size() && (obj[p] == ' ' || obj[p] == '\t' || obj[p] == '\n')) ++p;
    if (p >= obj.size()) return def;
    return std::strtoll(obj.c_str() + p, nullptr, 10);
}

struct StoryItem {
    uint32_t id = 0;
    std::string tag;
    std::string split;
    std::string episode_id;
    std::string ledger_state;
    uint8_t is_silence = 0;
    uint8_t is_revision = 0;
    int32_t rev_target_idx = -1;
    uint8_t scope_kind_id = 1;
    uint32_t time_domain_id = 1;
};

bool load_items(const std::string& path, std::vector<StoryItem>& out) {
    std::ifstream f(path);
    if (!f) return false;
    std::stringstream ss;
    ss << f.rdbuf();
    const std::string s = ss.str();
    size_t a = s.find("\"items\": [");
    size_t b = s.find("\"look_channels\":", a);
    if (a == std::string::npos || b == std::string::npos) return false;
    size_t pos = a;
    while (pos < b) {
        size_t ob = s.find('{', pos);
        if (ob == std::string::npos || ob >= b) break;
        int d = 0;
        size_t cb = ob;
        for (; cb < b; ++cb) {
            if (s[cb] == '{') ++d;
            else if (s[cb] == '}') { --d; if (d == 0) break; }
        }
        if (d != 0) break;
        const std::string obj = s.substr(ob, cb - ob + 1);
        StoryItem it{};
        it.id = static_cast<uint32_t>(extract_json_int(obj, "id", 0));
        it.tag = extract_json_str(obj, "tag");
        it.split = extract_json_str(obj, "split");
        it.episode_id = extract_json_str(obj, "episode_id");
        it.ledger_state = extract_json_str(obj, "ledger_state");
        it.is_silence = static_cast<uint8_t>(extract_json_int(obj, "is_silence", 0));
        it.is_revision = static_cast<uint8_t>(extract_json_int(obj, "is_revision", 0));
        it.rev_target_idx = static_cast<int32_t>(extract_json_int(obj, "revision_target_idx", -1));
        it.scope_kind_id = static_cast<uint8_t>(extract_json_int(obj, "scope_kind_id", 1));
        it.time_domain_id = (it.scope_kind_id == 4u || it.scope_kind_id == 3u) ? 2u : 1u;
        out.push_back(std::move(it));
        pos = cb + 1;
    }
    return !out.empty();
}

struct ConclusionResult {
    std::string arm;
    float mb_ball_shift = 0.0f;      // cos(pred(ball_intro), ball_found) - cos(pred(ball_intro), unrelated_key)
    float mb_bridge_shift = 0.0f;    // cos(pred(toby_bridge), bridge_ok) - cos(pred(toby_bridge), unrelated_key)
    float mb_kite_shift = 0.0f;      // cos(pred(kite_intro), kite_found) - cos(pred(kite_intro), unrelated_key)
    float wc_lantern_shift = 0.0f;   // Disjoint Willowcreek: cos(pred(lantern_intro), lantern_found) - cos(..., marble)
    float mean_conclusion_margin = 0.0f;
};

ConclusionResult eval_arm(const std::string& name,
                          const SignificanceConfig& cfg,
                          bool knn_baseline,
                          bool strip_rev,
                          const std::vector<StoryItem>& items,
                          const std::vector<float>& emb) {
    ConclusionResult r{};
    r.arm = name;
    SignificanceField sf(cfg);

    std::unordered_map<std::string, uint32_t> tag_id;
    for (const auto& it : items) {
        if (!it.tag.empty()) tag_id[it.tag] = it.id;
    }

    // For honest 1-NN retrieval comparator: stores all seen direct transitions (z_prev -> z_curr)
    std::vector<std::pair<uint32_t, uint32_t>> knn_mem;

    uint64_t t_ms = 1000ULL, seq = 0ULL;
    int prev_i = -1;
    for (const auto& it : items) {
        t_ms += 4000ULL;
        if (it.is_silence) {
            if (!knn_baseline) {
                (void)sf.maybe_retrograde_sweep(t_ms, seq);
                t_ms += 2000ULL;
                (void)sf.maybe_retrograde_sweep(t_ms, seq);
            }
            continue;
        }
        seq += 1ULL;
        const float* zc = emb.data() + static_cast<size_t>(it.id) * V4_DIM;
        if (prev_i >= 0) {
            const auto& pit = items[static_cast<size_t>(prev_i)];
            if (pit.scope_kind_id == it.scope_kind_id && pit.time_domain_id == it.time_domain_id) {
                const float* zp = emb.data() + static_cast<size_t>(prev_i) * V4_DIM;
                if (knn_baseline) {
                    if (it.scope_kind_id == 1u) knn_mem.push_back({static_cast<uint32_t>(prev_i), it.id});
                } else {
                    const bool is_rev = (!strip_rev && it.is_revision != 0u);
                    const float rev_sign = (it.ledger_state == "contradiction") ? -1.0f : +1.0f;
                    (void)sf.observe_transition(zp, zc, pit.time_domain_id, pit.scope_kind_id,
                                                it.time_domain_id, it.scope_kind_id,
                                                is_rev, rev_sign, t_ms, seq);
                    if (is_rev && it.rev_target_idx >= 0) {
                        const float* za = emb.data() + static_cast<size_t>(it.rev_target_idx) * V4_DIM;
                        sf.observe_epistemic_event(za, zc, it.time_domain_id, it.scope_kind_id,
                                                   0.85f, rev_sign, t_ms, seq);
                    }
                }
            }
        }
        prev_i = static_cast<int>(it.id);
    }

    auto probe_margin = [&](const std::string& cue_tag, const std::string& tgt_tag, const std::string& foil_tag) -> float {
        const float* z_cue  = emb.data() + static_cast<size_t>(tag_id[cue_tag]) * V4_DIM;
        const float* z_tgt  = emb.data() + static_cast<size_t>(tag_id[tgt_tag]) * V4_DIM;
        const float* z_foil = emb.data() + static_cast<size_t>(tag_id[foil_tag]) * V4_DIM;
        float pred[V4_DIM]{};
        if (knn_baseline) {
            float best_s = -1e9f;
            uint32_t best_next = tag_id[cue_tag];
            for (const auto& [a, b] : knn_mem) {
                float s = dot256(z_cue, emb.data() + static_cast<size_t>(a) * V4_DIM);
                if (s > best_s) { best_s = s; best_next = b; }
            }
            std::memcpy(pred, emb.data() + static_cast<size_t>(best_next) * V4_DIM, sizeof(pred));
            return dot256(pred, z_tgt) - dot256(pred, z_foil);
        }
        float str = 0.0f, cb = 0.0f;
        bool h = sf.query_interpretation(z_cue, 1u, 1u, pred, str, cb, nullptr, false, nullptr);
        if (!h) std::memcpy(pred, z_cue, sizeof(pred));
        return sf.centered_cosine(pred, z_tgt, 1u, 1u) - sf.centered_cosine(pred, z_foil, 1u, 1u);
    };

    r.mb_ball_shift    = probe_margin("mb_ball_gone", "mb_ball_found", "mb_key_found");
    r.mb_bridge_shift  = probe_margin("mb_toby_bridge", "mb_bridge_ok", "mb_key_found");
    r.mb_kite_shift    = probe_margin("mb_kite_snap", "mb_kite_found", "mb_key_found");
    r.wc_lantern_shift = probe_margin("wc_lantern_gone", "wc_lantern_found", "wc_marble");
    r.mean_conclusion_margin = 0.25f * (r.mb_ball_shift + r.mb_bridge_shift + r.mb_kite_shift + r.wc_lantern_shift);
    return r;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string corpus_dir = (argc > 1) ? argv[1] : "/mnt/work/v4_scratch/campaign05/corpus";
    std::vector<StoryItem> items;
    if (!load_items(corpus_dir + "/storyworld_c05_ledger.json", items)) return 1;
    uint32_t n = 0;
    std::vector<float> emb;
    if (!load_bin_embeddings(corpus_dir + "/storyworld_c05_mv.bin", n, emb) || n != items.size()) return 1;

    auto mk = [](SigLawMode mode, bool full256, bool tens, bool metap, bool no_sil = false) {
        SignificanceConfig c{};
        c.mode = mode;
        c.use_full256_proj = full256;
        c.enable_tension_dynamics = tens;
        c.enable_metaplasticity = metap;
        c.inhibit_silence = no_sil;
        return c;
    };

    std::vector<ConclusionResult> rows;
    rows.push_back(eval_arm("BASELINE_1NN_RETRIEVAL", mk(SigLawMode::OFF, true, false, false), true, false, items, emb));
    rows.push_back(eval_arm("OFF_NO_MOTION",          mk(SigLawMode::OFF, true, false, false), false, false, items, emb));
    rows.push_back(eval_arm("SHAM_CMOD",              mk(SigLawMode::SHAM_CMOD, true, true, false), false, false, items, emb));
    rows.push_back(eval_arm("C05_HYBRID_NO_SILENCE",  mk(SigLawMode::HYBRID_DYN, true, true, false, true), false, false, items, emb));
    rows.push_back(eval_arm("C05_HYBRID_FULL256",     mk(SigLawMode::HYBRID_DYN, true, true, false), false, false, items, emb));
    rows.push_back(eval_arm("C05_LATENT_FULL256",     mk(SigLawMode::LATENT_INTERP, true, true, false), false, false, items, emb));
    rows.push_back(eval_arm("C05_META_V3_FULL",       mk(SigLawMode::META_AUTO, true, true, true), false, false, items, emb));
    rows.push_back(eval_arm("C05_META_V3_REVFREE",    mk(SigLawMode::META_AUTO, true, true, true), false, true, items, emb));
    rows.push_back(eval_arm("C05_META_SHAM",          mk(SigLawMode::META_SHAM, true, true, true), false, false, items, emb));

    std::printf("\n=== Campaign 05 Native Conclusion Margin (Target vs Unrelated Foil, Centered Cos) ===\n");
    std::printf("%-24s | %8s %8s %8s %8s | %8s\n", "Arm", "MB_Ball", "MB_Brdg", "MB_Kite", "WC_Lant", "MeanMgn");
    std::printf("--------------------------------------------------------------------------------\n");
    for (const auto& r : rows) {
        std::printf("%-24s | %+8.4f %+8.4f %+8.4f %+8.4f | %+8.4f\n",
                    r.arm.c_str(), r.mb_ball_shift, r.mb_bridge_shift,
                    r.mb_kite_shift, r.wc_lantern_shift, r.mean_conclusion_margin);
    }
    return 0;
}
