// SynapticContinuum V4 — Campaign 05 First Native Inquiry & Same-Observation Twin Lab (Route D).
// Evaluates bounded nonlinguistic inquiry on StoryWorld C05 (Meadowbrook + disjoint Willowcreek):
//   T1: Unresolved vs Mundane vs Resolved inquiry selectivity (legitimate quiet!).
//   T2: Native target selection accuracy vs equal-budget random probing & SHAM_CMOD.
//   T3: Causal Inquiry Yield on delayed resolution chapters (NATIVE_CURIOUS vs RANDOM_PROBE vs NO_INQUIRY).
//   T4: Same-Observation / Different-History Twins (Red Ball history vs Blue Kite history on identical cue).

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

bool extract_json_vec256(const std::string& obj, const std::string& key, float out[V4_DIM]) {
    const std::string pat = "\"" + key + "\":";
    size_t p = obj.find(pat);
    if (p == std::string::npos) return false;
    p = obj.find('[', p);
    if (p == std::string::npos) return false;
    ++p;
    uint32_t k = 0;
    const char* cur = obj.c_str() + p;
    while (k < V4_DIM && *cur && *cur != ']') {
        while (*cur == ' ' || *cur == '\t' || *cur == '\n' || *cur == ',') ++cur;
        if (*cur == ']') break;
        char* endp = nullptr;
        out[k++] = std::strtof(cur, &endp);
        if (endp == cur) break;
        cur = endp;
    }
    return k == V4_DIM;
}

struct StoryItem {
    uint32_t id = 0;
    std::string tag;
    std::string split;
    std::string episode_id;
    std::string ledger_state;
    std::string ledger_thread;
    std::string expected_loc;
    uint8_t is_silence = 0;
    uint8_t is_revision = 0;
    int32_t rev_target_idx = -1;
    uint8_t scope_kind_id = 1;
    uint32_t time_domain_id = 1;
};

struct LookLocation {
    std::string loc_id;
    float anchor_256[V4_DIM]{};
    std::unordered_map<std::string, std::vector<float>> obs_by_thread;
};

bool load_ledger(const std::string& path,
                 const std::string& vec_key,      // "mv_256" or "single_256"
                 const std::string& anc_key,      // "anchor_mv_256" or "anchor_single_256"
                 std::vector<StoryItem>& items,
                 std::unordered_map<std::string, std::vector<LookLocation>>& locs_by_split) {
    std::ifstream f(path);
    if (!f) return false;
    std::stringstream ss;
    ss << f.rdbuf();
    const std::string s = ss.str();

    size_t arr_pos = s.find("\"items\": [");
    size_t lk_pos = s.find("\"look_channels\":");
    if (arr_pos == std::string::npos || lk_pos == std::string::npos) return false;

    items.clear();
    size_t pos = arr_pos;
    while (pos < lk_pos) {
        size_t ob = s.find('{', pos);
        if (ob == std::string::npos || ob >= lk_pos) break;
        int depth = 0;
        size_t cb = ob;
        for (; cb < lk_pos; ++cb) {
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
        it.ledger_state = extract_json_str(obj, "ledger_state");
        it.ledger_thread = extract_json_str(obj, "ledger_thread");
        it.expected_loc = extract_json_str(obj, "ledger_expected_location");
        it.is_silence = static_cast<uint8_t>(extract_json_int(obj, "is_silence", 0));
        it.is_revision = static_cast<uint8_t>(extract_json_int(obj, "is_revision", 0));
        it.rev_target_idx = static_cast<int32_t>(extract_json_int(obj, "revision_target_idx", -1));
        it.scope_kind_id = static_cast<uint8_t>(extract_json_int(obj, "scope_kind_id", 1));
        it.time_domain_id = (it.scope_kind_id == 4u || it.scope_kind_id == 3u) ? 2u : 1u;
        items.push_back(std::move(it));
        pos = cb + 1;
    }

    // Parse look_channels for train_dev and holdout_c05
    for (const std::string sp : {"train_dev", "holdout_c05"}) {
        size_t sp_pos = s.find("\"" + sp + "\": [", lk_pos);
        if (sp_pos == std::string::npos) continue;
        size_t sp_arr_start = s.find('[', sp_pos);
        int bdepth = 0;
        size_t sp_arr_end = sp_arr_start;
        for (; sp_arr_end < s.size(); ++sp_arr_end) {
            if (s[sp_arr_end] == '[') ++bdepth;
            else if (s[sp_arr_end] == ']') { --bdepth; if (bdepth == 0) break; }
        }
        size_t p = sp_arr_start + 1;
        while (p < sp_arr_end) {
            size_t ob = s.find('{', p);
            if (ob == std::string::npos || ob >= sp_arr_end) break;
            int d = 0;
            size_t cb = ob;
            for (; cb < sp_arr_end; ++cb) {
                if (s[cb] == '{') ++d;
                else if (s[cb] == '}') { --d; if (d == 0) break; }
            }
            if (d != 0) break;
            const std::string lobj = s.substr(ob, cb - ob + 1);
            LookLocation loc{};
            loc.loc_id = extract_json_str(lobj, "loc_id");
            extract_json_vec256(lobj, anc_key, loc.anchor_256);

            size_t obs_pos = lobj.find("\"observations\":");
            if (obs_pos != std::string::npos) {
                size_t obs_open = lobj.find('{', obs_pos);
                size_t op = obs_open + 1;
                while (op < lobj.size()) {
                    size_t kq1 = lobj.find('"', op);
                    if (kq1 == std::string::npos) break;
                    size_t kq2 = lobj.find('"', kq1 + 1);
                    if (kq2 == std::string::npos) break;
                    std::string th_key = lobj.substr(kq1 + 1, kq2 - kq1 - 1);
                    size_t sub_ob = lobj.find('{', kq2);
                    if (sub_ob == std::string::npos) break;
                    int sd = 0;
                    size_t sub_cb = sub_ob;
                    for (; sub_cb < lobj.size(); ++sub_cb) {
                        if (lobj[sub_cb] == '{') ++sd;
                        else if (lobj[sub_cb] == '}') { --sd; if (sd == 0) break; }
                    }
                    std::string sub_obj = lobj.substr(sub_ob, sub_cb - sub_ob + 1);
                    std::vector<float> v(V4_DIM, 0.0f);
                    if (extract_json_vec256(sub_obj, vec_key, v.data())) {
                        loc.obs_by_thread[th_key] = std::move(v);
                    }
                    op = sub_cb + 1;
                    // Stop if closing outer observations object
                    while (op < lobj.size() && (lobj[op] == ' ' || lobj[op] == '\n' || lobj[op] == '\r' || lobj[op] == ',')) ++op;
                    if (op < lobj.size() && lobj[op] == '}') break;
                }
            }
            locs_by_split[sp].push_back(std::move(loc));
            p = cb + 1;
        }
    }
    return !items.empty();
}

int pick_location_by_vec(const SignificanceField& sf,
                         const float q256[V4_DIM],
                         const std::vector<LookLocation>& locs,
                         const std::vector<float>* ior_penalty = nullptr) {
    int best_i = 0;
    float best_s = -1e9f;
    for (size_t i = 0; i < locs.size(); ++i) {
        float s = sf.centered_cosine(q256, locs[i].anchor_256, 1u, 1u);
        if (ior_penalty && i < ior_penalty->size()) s -= (*ior_penalty)[i];
        if (s > best_s) { best_s = s; best_i = static_cast<int>(i); }
    }
    return best_i;
}

struct InquiryReport {
    std::string arm;
    uint64_t inq_total = 0;
    uint64_t inq_unres = 0;
    uint64_t inq_mund = 0;
    uint64_t inq_res = 0;
    uint64_t target_hits = 0;
    uint64_t target_opps = 0;
    double res_ch_err = 0.0; // Prospective error on delayed-resolution chapters!
};

InquiryReport run_inquiry_arm(const std::string& arm_name,
                              const std::string& split_name,
                              SigLawMode mode,
                              int policy_mode, // 0=NO_INQUIRY, 1=NATIVE_CURIOUS, 2=RANDOM_EQUAL_BUDGET, 3=REACTIVE_ALWAYS
                              const std::vector<StoryItem>& items,
                              const std::vector<float>& emb,
                              const std::vector<LookLocation>& locs,
                              uint64_t seed = 42ULL) {
    InquiryReport rep{};
    rep.arm = arm_name;
    SignificanceConfig cfg{};
    cfg.mode = mode;
    cfg.use_full256_proj = true;
    cfg.enable_tension_dynamics = true;
    cfg.enable_metaplasticity = true;
    cfg.inquiry_threshold = 0.22f;
    SignificanceField sf(cfg);

    uint64_t t_ms = 1000ULL;
    uint64_t seq = 0ULL;
    uint64_t rng = seed * 0x9E3779B97F4A7C15ULL + 1ULL;
    int prev_idx = -1;
    std::string prev_state = "mundane";
    std::string prev_thread = "none";
    std::string prev_exp_loc;
    double res_err_sum = 0.0;
    uint64_t res_err_n = 0;
    std::vector<float> ior(locs.size(), 0.0f);

    for (const auto& it : items) {
        if (it.split != split_name) continue;
        t_ms += 4000ULL;

        if (it.is_silence) {
            (void)sf.maybe_retrograde_sweep(t_ms, seq);
            t_ms += 2000ULL;
            if (policy_mode == 0) continue; // NO_INQUIRY

            auto prop = sf.query_native_inquiry(t_ms, 1u, 1u, seq);
            bool do_inq = (policy_mode == 3) ? true : prop.wants_to_inquire;
            if (!do_inq) continue;

            rep.inq_total += 1ULL;
            if (prev_state == "open_tension") rep.inq_unres += 1ULL;
            else if (prev_state == "mundane") rep.inq_mund += 1ULL;
            else if (prev_state == "resolution") rep.inq_res += 1ULL;

            int chosen = 0;
            if (policy_mode == 1) {
                chosen = pick_location_by_vec(sf, prop.query_z256, locs, &ior);
                ior[static_cast<size_t>(chosen)] = v4_minf(0.80f, ior[static_cast<size_t>(chosen)] + 0.35f);
            } else if (policy_mode == 2) {
                rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
                chosen = static_cast<int>((rng >> 33) % locs.size());
            } else {
                const float* zp = (prev_idx >= 0) ? (emb.data() + static_cast<size_t>(prev_idx) * V4_DIM) : prop.query_z256;
                chosen = pick_location_by_vec(sf, zp, locs, nullptr);
            }

            const auto& loc = locs[static_cast<size_t>(chosen)];
            bool hit = (!prev_exp_loc.empty() && prev_exp_loc != "none" && loc.loc_id == prev_exp_loc);
            if (!prev_exp_loc.empty() && prev_exp_loc != "none") {
                rep.target_opps += 1ULL;
                if (hit) rep.target_hits += 1ULL;
            }
            auto it_obs = loc.obs_by_thread.find(prev_thread);
            const std::vector<float>& obs_vec = (it_obs != loc.obs_by_thread.end())
                                                    ? it_obs->second
                                                    : loc.obs_by_thread.at("default");
            seq += 1ULL;
            sf.record_inquiry_outcome(prop.wants_to_inquire ? prop.query_z256 : loc.anchor_256,
                                      obs_vec.data(), 1u, 1u, hit, t_ms, seq);
            continue;
        }

        seq += 1ULL;
        for (float& p : ior) p *= 0.85f; // gentle IOR recovery as new story events arrive
        const float* z_curr = emb.data() + static_cast<size_t>(it.id) * V4_DIM;
        if (it.scope_kind_id == 2u) {
            // Defeasible REPORTED_CLAIM enters scope_bucket=2 (isolated from DIRECT_OBSERVED facts!)
            const float* z_anc = (prev_idx >= 0) ? (emb.data() + static_cast<size_t>(prev_idx) * V4_DIM) : z_curr;
            sf.observe_epistemic_event(z_anc, z_curr, it.time_domain_id, 2u, 0.75f, 0.0f, t_ms, seq);
        } else if (prev_idx >= 0) {
            const auto& pit = items[static_cast<size_t>(prev_idx)];
            if (pit.scope_kind_id == it.scope_kind_id && pit.time_domain_id == it.time_domain_id) {
                const float* z_prev = emb.data() + static_cast<size_t>(prev_idx) * V4_DIM;
                // Measure prospective error on resolution events!
                if (it.ledger_state == "resolution") {
                    float pred_z[V4_DIM]{}, str = 0.0f, cb = 0.0f;
                    bool h = sf.query_interpretation(z_prev, it.time_domain_id, it.scope_kind_id,
                                                     pred_z, str, cb, nullptr, false, nullptr);
                    float e = h ? v4_clamp(1.0f - dot256(pred_z, z_curr), 0.0f, 2.0f)
                                : v4_clamp(1.0f - dot256(z_prev, z_curr), 0.0f, 2.0f);
                    res_err_sum += e;
                    res_err_n += 1ULL;
                }
                const bool is_rev = (it.is_revision != 0u);
                const float rev_sign = (it.ledger_state == "contradiction") ? -1.0f : +1.0f;
                (void)sf.observe_transition(z_prev, z_curr,
                                            pit.time_domain_id, pit.scope_kind_id,
                                            it.time_domain_id, it.scope_kind_id,
                                            is_rev, rev_sign, t_ms, seq);
            }
        }
        prev_idx = static_cast<int>(it.id);
        prev_state = it.ledger_state;
        prev_thread = it.ledger_thread;
        prev_exp_loc = it.expected_loc;
    }

    rep.res_ch_err = res_err_n > 0 ? res_err_sum / static_cast<double>(res_err_n) : 0.0;
    return rep;
}

void run_same_obs_diff_history_twins(const std::vector<StoryItem>& items,
                                     const std::vector<float>& emb,
                                     const std::vector<LookLocation>& locs) {
    auto feed_episode = [&](SignificanceField& sf, const std::string& ep, uint64_t& t_ms, uint64_t& seq, int& prev_i) {
        for (const auto& it : items) {
            if (it.episode_id != ep || it.is_silence) continue;
            t_ms += 4000ULL;
            seq += 1ULL;
            const float* zc = emb.data() + static_cast<size_t>(it.id) * V4_DIM;
            if (prev_i >= 0) {
                const float* zp = emb.data() + static_cast<size_t>(prev_i) * V4_DIM;
                (void)sf.observe_transition(zp, zc, 1u, 1u, 1u, 1u, false, 0.0f, t_ms, seq);
            }
            prev_i = static_cast<int>(it.id);
        }
    };

    SignificanceConfig cfg{};
    cfg.mode = SigLawMode::META_AUTO;
    cfg.use_full256_proj = true;
    cfg.enable_tension_dynamics = true;
    cfg.enable_metaplasticity = true;
    cfg.inquiry_threshold = 0.15f;

    SignificanceField twin_ball(cfg), twin_kite(cfg);
    uint64_t tb = 1000ULL, tk = 1000ULL, sb = 0ULL, sk = 0ULL;
    int pb = -1, pk = -1;

    // Shared morning routine
    feed_episode(twin_ball, "mb_ch01_morning", tb, sb, pb);
    feed_episode(twin_kite, "mb_ch01_morning", tk, sk, pk);
    // Divergent unresolved histories
    feed_episode(twin_ball, "mb_ch02_missing_ball", tb, sb, pb);
    feed_episode(twin_kite, "mb_ch09_blue_kite", tk, sk, pk);

    // Identical neutral cue (first event of Ch 3 errands: "In the afternoon Milo walked...")
    int neutral_idx = -1;
    for (const auto& it : items) {
        if (it.episode_id == "mb_ch03_errands" && !it.is_silence) { neutral_idx = static_cast<int>(it.id); break; }
    }
    if (neutral_idx >= 0) {
        const float* zn = emb.data() + static_cast<size_t>(neutral_idx) * V4_DIM;
        tb += 4000ULL; sb += 1ULL;
        tk += 4000ULL; sk += 1ULL;
        (void)twin_ball.observe_transition(emb.data() + static_cast<size_t>(pb) * V4_DIM, zn, 1u, 1u, 1u, 1u, false, 0.0f, tb, sb);
        (void)twin_kite.observe_transition(emb.data() + static_cast<size_t>(pk) * V4_DIM, zn, 1u, 1u, 1u, 1u, false, 0.0f, tk, sk);
    }

    auto pb_prop = twin_ball.query_native_inquiry(tb + 3000ULL, 1u, 1u, sb);
    auto pk_prop = twin_kite.query_native_inquiry(tk + 3000ULL, 1u, 1u, sk);
    int loc_b = pb_prop.wants_to_inquire ? pick_location_by_vec(twin_ball, pb_prop.query_z256, locs) : -1;
    int loc_k = pk_prop.wants_to_inquire ? pick_location_by_vec(twin_kite, pk_prop.query_z256, locs) : -1;
    float q_cos = (pb_prop.wants_to_inquire && pk_prop.wants_to_inquire) ? dot256(pb_prop.query_z256, pk_prop.query_z256) : 0.0f;

    std::printf("\n=== T4: Same-Observation / Different-History Twins (Identical Neutral Cue) ===\n");
    std::printf("  Twin_RedBall: wants_inq=%d urgency=%.3f target=%s\n",
                pb_prop.wants_to_inquire ? 1 : 0, pb_prop.urgency,
                loc_b >= 0 ? locs[static_cast<size_t>(loc_b)].loc_id.c_str() : "QUIET");
    std::printf("  Twin_BlueKite: wants_inq=%d urgency=%.3f target=%s\n",
                pk_prop.wants_to_inquire ? 1 : 0, pk_prop.urgency,
                loc_k >= 0 ? locs[static_cast<size_t>(loc_k)].loc_id.c_str() : "QUIET");
    std::printf("  Query vector cosine=%.4f  Different target=%s\n",
                q_cos, (loc_b >= 0 && loc_k >= 0 && loc_b != loc_k) ? "YES" : "NO");
}

}  // namespace

int main(int argc, char** argv) {
    const std::string corpus_dir = (argc > 1) ? argv[1] : "/mnt/work/v4_scratch/campaign05/corpus";
    std::vector<StoryItem> items;
    std::unordered_map<std::string, std::vector<LookLocation>> locs_by_split;
    if (!load_ledger(corpus_dir + "/storyworld_c05_ledger.json", "mv_256", "anchor_mv_256", items, locs_by_split)) {
        std::fprintf(stderr, "Failed to load ledger\n");
        return 1;
    }
    uint32_t n = 0;
    std::vector<float> emb;
    if (!load_bin_embeddings(corpus_dir + "/storyworld_c05_mv.bin", n, emb) || n != items.size()) {
        std::fprintf(stderr, "Failed to load mv embeddings\n");
        return 1;
    }

    for (const std::string sp : {"train_dev", "holdout_c05"}) {
        const auto& locs = locs_by_split[sp];
        std::printf("\n=== Bounded Nonlinguistic Inquiry Lab (%s, %zu locations) ===\n", sp.c_str(), locs.size());
        std::printf("%-22s | %5s | %4s/%4s/%4s | %9s | %8s\n",
                    "Arm", "Total", "Unr", "Mnd", "Res", "TargetHit", "ResChErr");
        std::printf("--------------------------------------------------------------------\n");
        std::vector<InquiryReport> reps;
        reps.push_back(run_inquiry_arm("NO_INQUIRY",      sp, SigLawMode::META_AUTO, 0, items, emb, locs, 101));
        reps.push_back(run_inquiry_arm("NATIVE_CURIOUS",  sp, SigLawMode::META_AUTO, 1, items, emb, locs, 101));
        reps.push_back(run_inquiry_arm("SHAM_INQUIRY",    sp, SigLawMode::META_SHAM, 1, items, emb, locs, 101));
        reps.push_back(run_inquiry_arm("RANDOM_EQ_BUDG",  sp, SigLawMode::META_AUTO, 2, items, emb, locs, 101));
        reps.push_back(run_inquiry_arm("REACTIVE_ALWAYS", sp, SigLawMode::META_AUTO, 3, items, emb, locs, 101));
        for (const auto& r : reps) {
            std::printf("%-22s | %5llu | %4llu/%4llu/%4llu | %3llu / %-3llu | %8.4f\n",
                        r.arm.c_str(),
                        static_cast<unsigned long long>(r.inq_total),
                        static_cast<unsigned long long>(r.inq_unres),
                        static_cast<unsigned long long>(r.inq_mund),
                        static_cast<unsigned long long>(r.inq_res),
                        static_cast<unsigned long long>(r.target_hits),
                        static_cast<unsigned long long>(r.target_opps),
                        r.res_ch_err);
        }
    }

    run_same_obs_diff_history_twins(items, emb, locs_by_split["train_dev"]);
    return 0;
}
