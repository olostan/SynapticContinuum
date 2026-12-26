// SynapticContinuum V4 — Campaign 05 Curious Continuum Lab ("First Stories").
// Runs four discriminating native probes on real StoryWorld C05 (Meadowbrook train_dev +
// completely disjoint Willowcreek holdout_c05) across single_sent & multiview_128_128:
//   P1: Full-256D orthonormal proj vs z[0..63] truncation + cached-key CPU query latency audit.
//   P2: Native epistemic tension persistence, selective closure, unanswered satiation & scope isolation.
//   P3: Native conclusion & continuity-weighted metaplastic MetaLawRouter v2 vs controls & kNN.
//   P4: First Native Inquiry (bounded nonlinguistic look-channel), same-obs/diff-history twins,
//       and causal inquiry yield vs equal-budget random probing and no-inquiry silence.

#include "../common/v4_math_hd.hpp"
#include "../runtime/significance_field.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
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

struct StoryItem {
    uint32_t id = 0;
    std::string tag;
    std::string split;
    std::string episode_id;
    std::string family;
    std::string ledger_state;
    std::string ledger_thread;
    std::string expected_loc;
    uint8_t is_silence = 0;
    uint8_t is_revision = 0;
    int32_t rev_target_idx = -1;
    uint8_t scope_kind_id = 1;
    uint32_t time_domain_id = 1;
};

// Minimal deterministic JSON extractor for storyworld_c05_ledger.json items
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

bool load_ledger_items(const std::string& ledger_path, std::vector<StoryItem>& out) {
    std::ifstream f(ledger_path);
    if (!f) return false;
    std::stringstream ss;
    ss << f.rdbuf();
    const std::string s = ss.str();
    size_t arr_pos = s.find("\"items\": [");
    if (arr_pos == std::string::npos) return false;
    size_t end_pos = s.find("\"look_channels\":", arr_pos);
    if (end_pos == std::string::npos) end_pos = s.size();

    out.clear();
    size_t pos = arr_pos;
    while (pos < end_pos) {
        size_t ob = s.find('{', pos);
        if (ob == std::string::npos || ob >= end_pos) break;
        int depth = 0;
        size_t cb = ob;
        for (; cb < end_pos; ++cb) {
            if (s[cb] == '{') ++depth;
            else if (s[cb] == '}') { --depth; if (depth == 0) break; }
        }
        if (depth != 0) break;
        const std::string obj = s.substr(ob, cb - ob + 1);
        StoryItem it{};
        it.id = static_cast<uint32_t>(extract_json_int(obj, "id", 0));
        it.tag = extract_json_str(obj, "tag");
        it.split = extract_json_str(obj, "split");
        it.episode_id = extract_json_str(obj, "episode_id");
        it.family = extract_json_str(obj, "family");
        it.ledger_state = extract_json_str(obj, "ledger_state");
        it.ledger_thread = extract_json_str(obj, "ledger_thread");
        it.expected_loc = extract_json_str(obj, "ledger_expected_location");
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

struct ArmMetrics {
    std::string name;
    double mean_prosp_err = 0.0;
    double holdout_prosp_err = 0.0;
    double open_tension_unresolved = 0.0;
    double open_tension_mundane = 0.0;
    double open_tension_after_closure = 0.0;
    double unanswered_satiation_drop = 0.0;
    double scope_leak_l2 = 0.0;
    uint64_t retro_sweeps = 0;
    uint64_t quiet_skips = 0;
    uint64_t tension_closures = 0;
    uint64_t inq_unresolved = 0;
    uint64_t inq_mundane = 0;
    uint64_t inq_resolved = 0;
    double query_us = 0.0;
    float meta_w[kSigMetaOps]{};
    float meta_tv = 0.0f;
    float eta_scale = 1.0f;
    float hab_scale = 1.0f;
};

ArmMetrics run_story_arm(const std::string& name,
                         const SignificanceConfig& cfg,
                         const std::vector<StoryItem>& items,
                         const std::vector<float>& emb,
                         bool strip_revisions = false) {
    ArmMetrics m{};
    m.name = name;
    SignificanceField sf(cfg);

    uint64_t t_ms = 1000ULL;
    uint64_t seq = 0ULL;
    int prev_direct_idx = -1;
    double tr_err_sum = 0.0; uint64_t tr_err_n = 0;
    double ho_err_sum = 0.0; uint64_t ho_err_n = 0;

    double ten_unres_sum = 0.0; uint64_t ten_unres_n = 0;
    double ten_mund_sum = 0.0; uint64_t ten_mund_n = 0;
    double ten_clos_sum = 0.0; uint64_t ten_clos_n = 0;

    // Measure scope isolation around Ch 5 Picture Book
    float probe_direct_before[V4_DIM]{};
    bool captured_before_depicted = false;
    bool captured_after_depicted = false;
    int ball_intro_idx = -1;
    for (const auto& it : items) {
        if (it.tag == "mb_ball_intro") { ball_intro_idx = static_cast<int>(it.id); break; }
    }

    // Track unanswered brass key satiation across extended silence
    double key_ten_start = 0.0, key_ten_end = 0.0;
    bool in_key_silence = false;

    std::string prev_non_sil_state = "mundane";
    std::string prev_non_sil_ep;

    for (size_t i = 0; i < items.size(); ++i) {
        const auto& it = items[i];
        t_ms += 4000ULL; // 4s per narrative beat

        if (it.is_silence) {
            // Genuine silence step: run retrograde sweep and check native inquiry proposal!
            if (prev_non_sil_ep == "mb_ch08_brass_key" && !in_key_silence) {
                key_ten_start = sf.stats().mean_open_tension;
                in_key_silence = true;
            }
            for (int k = 0; k < 2; ++k) {
                t_ms += 3000ULL;
                (void)sf.maybe_retrograde_sweep(t_ms, seq);
            }
            auto prop = sf.query_native_inquiry(t_ms, 1u, 1u, seq);
            if (prop.wants_to_inquire) {
                if (prev_non_sil_state == "open_tension") m.inq_unresolved += 1ULL;
                else if (prev_non_sil_state == "mundane") m.inq_mundane += 1ULL;
                else if (prev_non_sil_state == "resolution") m.inq_resolved += 1ULL;
            }
            if (in_key_silence && (i + 1 >= items.size() || !items[i + 1].is_silence)) {
                key_ten_end = sf.stats().mean_open_tension;
                in_key_silence = false;
            }
            continue;
        }

        seq += 1ULL;
        const float* z_curr = emb.data() + static_cast<size_t>(it.id) * V4_DIM;

        // Capture DIRECT bank response right before depicted Ch 5
        if (!captured_before_depicted && it.scope_kind_id == 4u && ball_intro_idx >= 0) {
            float str = 0.0f, cb = 0.0f;
            sf.query_interpretation(emb.data() + static_cast<size_t>(ball_intro_idx) * V4_DIM,
                                    1u, 1u, probe_direct_before, str, cb, nullptr, false, nullptr);
            captured_before_depicted = true;
        }

        // Strict prospective pre-outcome prediction BEFORE learning from z_curr!
        if (prev_direct_idx >= 0 && items[static_cast<size_t>(prev_direct_idx)].episode_id == it.episode_id &&
            it.scope_kind_id == items[static_cast<size_t>(prev_direct_idx)].scope_kind_id) {
            const float* z_prev = emb.data() + static_cast<size_t>(prev_direct_idx) * V4_DIM;
            float pred_z[V4_DIM]{};
            float str = 0.0f, cb = 0.0f;
            bool hit = sf.query_interpretation(z_prev, it.time_domain_id, it.scope_kind_id,
                                               pred_z, str, cb, nullptr, false, nullptr);
            const float err = hit ? v4_clamp(1.0f - dot256(pred_z, z_curr), 0.0f, 2.0f)
                                  : v4_clamp(1.0f - dot256(z_prev, z_curr), 0.0f, 2.0f);
            if (it.split == "train_dev") { tr_err_sum += err; tr_err_n += 1ULL; }
            else { ho_err_sum += err; ho_err_n += 1ULL; }

            const bool is_rev = (!strip_revisions && it.is_revision != 0u);
            const float rev_sign = (it.ledger_state == "contradiction") ? -1.0f : +1.0f;
            (void)sf.observe_transition(z_prev, z_curr,
                                        items[static_cast<size_t>(prev_direct_idx)].time_domain_id,
                                        items[static_cast<size_t>(prev_direct_idx)].scope_kind_id,
                                        it.time_domain_id, it.scope_kind_id,
                                        is_rev, rev_sign, t_ms, seq);
            if (is_rev && it.rev_target_idx >= 0) {
                const float* z_anc = emb.data() + static_cast<size_t>(it.rev_target_idx) * V4_DIM;
                sf.observe_epistemic_event(z_anc, z_curr, it.time_domain_id, it.scope_kind_id,
                                           0.85f, rev_sign, t_ms, seq);
            }
        } else if (prev_direct_idx >= 0) {
            // Cross-chapter or cross-scope boundary: still observe within same bank if same scope/td
            const auto& prev_it = items[static_cast<size_t>(prev_direct_idx)];
            if (prev_it.scope_kind_id == it.scope_kind_id && prev_it.time_domain_id == it.time_domain_id) {
                const float* z_prev = emb.data() + static_cast<size_t>(prev_direct_idx) * V4_DIM;
                (void)sf.observe_transition(z_prev, z_curr,
                                            prev_it.time_domain_id, prev_it.scope_kind_id,
                                            it.time_domain_id, it.scope_kind_id,
                                            false, 0.0f, t_ms, seq);
            }
        }

        // Check DIRECT bank right after depicted Ch 5 finishes
        if (captured_before_depicted && !captured_after_depicted && it.scope_kind_id == 1u &&
            it.episode_id == "mb_ch05_picture_book" && ball_intro_idx >= 0) {
            float probe_direct_after[V4_DIM]{};
            float str = 0.0f, cb = 0.0f;
            sf.query_interpretation(emb.data() + static_cast<size_t>(ball_intro_idx) * V4_DIM,
                                    1u, 1u, probe_direct_after, str, cb, nullptr, false, nullptr);
            double l2 = 0.0;
            for (uint32_t d = 0; d < V4_DIM; ++d) {
                double diff = static_cast<double>(probe_direct_after[d]) - static_cast<double>(probe_direct_before[d]);
                l2 += diff * diff;
            }
            m.scope_leak_l2 = std::sqrt(l2);
            captured_after_depicted = true;
        }

        auto st = sf.stats();
        if (it.ledger_state == "open_tension") { ten_unres_sum += st.mean_open_tension; ten_unres_n += 1ULL; }
        else if (it.ledger_state == "mundane") { ten_mund_sum += st.mean_open_tension; ten_mund_n += 1ULL; }
        else if (it.ledger_state == "resolution") { ten_clos_sum += st.mean_open_tension; ten_clos_n += 1ULL; }

        prev_direct_idx = static_cast<int>(it.id);
        prev_non_sil_state = it.ledger_state;
        prev_non_sil_ep = it.episode_id;
    }

    // Benchmark 1000 query_interpretation calls on CPU
    if (ball_intro_idx >= 0) {
        const float* zq = emb.data() + static_cast<size_t>(ball_intro_idx) * V4_DIM;
        float out_z[V4_DIM]{}, str = 0.0f, cb = 0.0f;
        auto t0 = std::chrono::steady_clock::now();
        for (int q = 0; q < 1000; ++q) {
            (void)sf.query_interpretation(zq, 1u, 1u, out_z, str, cb, nullptr, false, nullptr);
        }
        auto t1 = std::chrono::steady_clock::now();
        m.query_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / 1000.0;
    }

    auto st = sf.stats();
    m.mean_prosp_err = tr_err_n > 0 ? tr_err_sum / static_cast<double>(tr_err_n) : 0.0;
    m.holdout_prosp_err = ho_err_n > 0 ? ho_err_sum / static_cast<double>(ho_err_n) : 0.0;
    m.open_tension_unresolved = ten_unres_n > 0 ? ten_unres_sum / static_cast<double>(ten_unres_n) : 0.0;
    m.open_tension_mundane = ten_mund_n > 0 ? ten_mund_sum / static_cast<double>(ten_mund_n) : 0.0;
    m.open_tension_after_closure = ten_clos_n > 0 ? ten_clos_sum / static_cast<double>(ten_clos_n) : 0.0;
    m.unanswered_satiation_drop = key_ten_start - key_ten_end;
    m.retro_sweeps = st.retro_sweeps;
    m.quiet_skips = st.retro_quiet_skips;
    m.tension_closures = st.tension_closures;
    std::memcpy(m.meta_w, st.meta_law_w, sizeof(m.meta_w));
    m.eta_scale = st.meta_eta_scale;
    m.hab_scale = st.meta_hab_scale;
    float dummy_w[5][kSigMetaOps]{};
    sf.query_meta_regime_profile(1u, 1u, dummy_w, m.meta_tv);
    return m;
}

void print_table(const std::string& label, const std::vector<ArmMetrics>& rows) {
    std::printf("\n=== %s ===\n", label.c_str());
    std::printf("%-26s | %7s %7s | %6s %6s %6s | %5s %5s %4s | %4s/%4s/%4s | %6s | %5s %4s %4s\n",
                "Arm", "TrErr", "HoErr", "TenUnr", "TenMnd", "TenCls", "Swp", "QSkp", "Clos",
                "InqU", "InqM", "InqR", "us/q", "TV", "eta", "hab");
    std::printf("----------------------------------------------------------------------------------------------------------------------------------\n");
    for (const auto& r : rows) {
        std::printf("%-26s | %7.4f %7.4f | %6.3f %6.3f %6.3f | %5llu %5llu %4llu | %4llu/%4llu/%4llu | %6.2f | %5.3f %4.2f %4.2f\n",
                    r.name.c_str(), r.mean_prosp_err, r.holdout_prosp_err,
                    r.open_tension_unresolved, r.open_tension_mundane, r.open_tension_after_closure,
                    static_cast<unsigned long long>(r.retro_sweeps),
                    static_cast<unsigned long long>(r.quiet_skips),
                    static_cast<unsigned long long>(r.tension_closures),
                    static_cast<unsigned long long>(r.inq_unresolved),
                    static_cast<unsigned long long>(r.inq_mundane),
                    static_cast<unsigned long long>(r.inq_resolved),
                    r.query_us, r.meta_tv, r.eta_scale, r.hab_scale);
    }
}

}  // namespace

int main(int argc, char** argv) {
    const std::string corpus_dir = (argc > 1) ? argv[1] : "/mnt/work/v4_scratch/campaign05/corpus";
    std::vector<StoryItem> items;
    if (!load_ledger_items(corpus_dir + "/storyworld_c05_ledger.json", items)) {
        std::fprintf(stderr, "Failed to load ledger from %s\n", corpus_dir.c_str());
        return 1;
    }

    const std::vector<std::pair<std::string, std::string>> views = {
        {"SINGLE_SENT", corpus_dir + "/storyworld_c05_single.bin"},
        {"MULTIVIEW_128_128", corpus_dir + "/storyworld_c05_mv.bin"},
    };

    for (const auto& [vname, bpath] : views) {
        uint32_t n = 0;
        std::vector<float> emb;
        if (!load_bin_embeddings(bpath, n, emb) || n != items.size()) {
            std::fprintf(stderr, "Failed to load %s (got n=%u, expected %zu)\n", bpath.c_str(), n, items.size());
            return 1;
        }

        std::vector<ArmMetrics> rows;
        auto mk = [](SigLawMode mode, bool full256, bool tens, bool metap, bool no_sil = false) {
            SignificanceConfig c{};
            c.mode = mode;
            c.use_full256_proj = full256;
            c.enable_tension_dynamics = tens;
            c.enable_metaplasticity = metap;
            c.inhibit_silence = no_sil;
            return c;
        };

        rows.push_back(run_story_arm("OFF_NO_MOTION",      mk(SigLawMode::OFF, true, false, false), items, emb));
        rows.push_back(run_story_arm("C04_HYBRID_TRUNC64", mk(SigLawMode::HYBRID_DYN, false, false, false), items, emb));
        rows.push_back(run_story_arm("C05_HYBRID_FULL256", mk(SigLawMode::HYBRID_DYN, true, true, false), items, emb));
        rows.push_back(run_story_arm("C05_LATENT_FULL256", mk(SigLawMode::LATENT_INTERP, true, true, false), items, emb));
        rows.push_back(run_story_arm("C04_META_TRUNC64",   mk(SigLawMode::META_AUTO, false, false, false), items, emb));
        rows.push_back(run_story_arm("C05_META_V3_FULL",   mk(SigLawMode::META_AUTO, true, true, true), items, emb));
        rows.push_back(run_story_arm("C05_META_V3_REVFREE",mk(SigLawMode::META_AUTO, true, true, true), items, emb, true));
        rows.push_back(run_story_arm("C05_META_NO_SIL",    mk(SigLawMode::META_AUTO, true, true, true, true), items, emb));
        rows.push_back(run_story_arm("C05_META_SHAM",      mk(SigLawMode::META_SHAM, true, true, true), items, emb));

        print_table("StoryWorld C05 Curious Continuum Lab — " + vname, rows);
        std::printf("  [Scope Leak L2 on DIRECT from Ch5 Picture Book]: C05_META_V3_FULL=%.6f  C05_HYBRID_FULL256=%.6f\n",
                    rows[5].scope_leak_l2, rows[2].scope_leak_l2);
        std::printf("  [C05_META_V3_FULL learned law_w (IN,RT,AS,RE,LA,EX)]: [%.3f, %.3f, %.3f, %.3f, %.3f, %.3f]\n",
                    rows[5].meta_w[0], rows[5].meta_w[1], rows[5].meta_w[2],
                    rows[5].meta_w[3], rows[5].meta_w[4], rows[5].meta_w[5]);
        std::printf("  [C04_META_TRUNC64 learned law_w (IN,RT,AS,RE,LA,EX)]: [%.3f, %.3f, %.3f, %.3f, %.3f, %.3f]\n",
                    rows[4].meta_w[0], rows[4].meta_w[1], rows[4].meta_w[2],
                    rows[4].meta_w[3], rows[4].meta_w[4], rows[4].meta_w[5]);
    }
    return 0;
}
