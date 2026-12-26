// SynapticContinuum V4 — Campaign 05 Wave 2: Competing-Laws Shootout for Zero-Oracle
// Recognition of Informative Experiences & Multi-Step Native IOR Epistemic Foraging.
//
// Compares four selectable InfoGainLaws on StoryWorld C05 (Meadowbrook + disjoint Willowcreek):
//   - IG1_RELEVANCE_NOVELTY (zero-oracle: Relev * Novelty * (1 + dH))
//   - IG2_LEARNING_PROGRESS (zero-oracle: Oudeyer-Kaplan 1-step error drop)
//   - IG3_PURE_SURPRISE     (zero-oracle: Itti-Baldi raw forward surprise)
//   - IG0_ORACLE_EXTERNAL   (external-label upper bound comparator ONLY)
// Plus NO_INQUIRY, RANDOM_EQ_BUDG, and REACTIVE_ALWAYS controls.
// Measures: Zero-Oracle Recognition Precision/Recall/F1, Multi-Step Target Discovery Rate,
// Legitimate Quiet / Unresolvable Disengagement, and Downstream Resolution-Chapter Error!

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
            extract_json_vec256(lobj, "anchor_mv_256", loc.anchor_256);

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
                    if (extract_json_vec256(sub_obj, "mv_256", v.data())) {
                        loc.obs_by_thread[th_key] = std::move(v);
                    }
                    op = sub_cb + 1;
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

int pick_loc_native(const SignificanceField& sf,
                    const float q256[V4_DIM],
                    const std::vector<LookLocation>& locs) {
    int best_i = 0;
    float best_s = -1e9f;
    for (size_t i = 0; i < locs.size(); ++i) {
        const float s = sf.centered_cosine(q256, locs[i].anchor_256, 1u, 1u);
        if (s > best_s) { best_s = s; best_i = static_cast<int>(i); }
    }
    return best_i;
}

struct ShootoutRow {
    std::string name;
    uint64_t total_inq = 0;
    uint64_t tp = 0, fp = 0, fn = 0, tn = 0;
    uint64_t target_hits = 0, target_opps = 0;
    uint64_t disengagements = 0;
    double res_ch_err = 0.0;
    double mean_ig_hit = 0.0;
    double mean_ig_empty = 0.0;
};

ShootoutRow run_arm(const std::string& name,
                    const std::string& split,
                    InfoGainLaw ig_law,
                    float ig_thresh,
                    int policy_mode, // 0=NO_INQ, 1=NATIVE_FORAGE, 2=RANDOM_EQ, 3=REACTIVE
                    const std::vector<StoryItem>& items,
                    const std::vector<float>& emb,
                    const std::vector<LookLocation>& locs,
                    uint64_t seed = 42ULL) {
    ShootoutRow r{};
    r.name = name;
    SignificanceConfig cfg{};
    cfg.mode = SigLawMode::META_AUTO;
    cfg.use_full256_proj = true;
    cfg.enable_tension_dynamics = true;
    cfg.enable_metaplasticity = true;
    cfg.inquiry_threshold = 0.22f;
    cfg.info_gain_law = ig_law;
    cfg.info_gain_threshold = ig_thresh;
    SignificanceField sf(cfg);

    uint64_t t_ms = 1000ULL, seq = 0ULL;
    uint64_t rng = seed * 0x9E3779B97F4A7C15ULL + 7ULL;
    int prev_i = -1;
    std::string prev_thread = "none", prev_exp_loc;
    double res_err_sum = 0.0; uint64_t res_err_n = 0;
    double ig_hit_sum = 0.0; uint64_t ig_hit_n = 0;
    double ig_emp_sum = 0.0; uint64_t ig_emp_n = 0;

    for (const auto& it : items) {
        if (it.split != split) continue;
        t_ms += 4000ULL;

        if (it.is_silence) {
            (void)sf.maybe_retrograde_sweep(t_ms, seq);
            t_ms += 2000ULL;
            if (policy_mode == 0) continue;

            auto prop = sf.query_native_inquiry(t_ms, 1u, 1u, seq);
            bool do_inq = (policy_mode == 3) ? true : prop.wants_to_inquire;
            if (!do_inq) continue;

            r.total_inq += 1ULL;
            int chosen = 0;
            if (policy_mode == 1) {
                chosen = pick_loc_native(sf, prop.query_z256, locs);
            } else if (policy_mode == 2) {
                rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
                chosen = static_cast<int>((rng >> 33) % locs.size());
            } else {
                const float* zp = (prev_i >= 0) ? (emb.data() + static_cast<size_t>(prev_i) * V4_DIM) : prop.query_z256;
                chosen = pick_loc_native(sf, zp, locs);
            }

            const auto& loc = locs[static_cast<size_t>(chosen)];
            const bool true_hit = (!prev_exp_loc.empty() && prev_exp_loc != "none" && loc.loc_id == prev_exp_loc);
            if (!prev_exp_loc.empty() && prev_exp_loc != "none") {
                r.target_opps += 1ULL;
                if (true_hit) r.target_hits += 1ULL;
            }
            auto it_obs = loc.obs_by_thread.find(prev_thread);
            const std::vector<float>& obs_vec = (it_obs != loc.obs_by_thread.end())
                                                    ? it_obs->second
                                                    : loc.obs_by_thread.at("default");
            seq += 1ULL;
            bool rec = false;
            // Notice: true_hit is ONLY used when ig_law == ORACLE_EXTERNAL; all native laws IGNORE it!
            const float ig = sf.record_inquiry_outcome(
                prop.wants_to_inquire ? prop.query_z256 : loc.anchor_256,
                obs_vec.data(), 1u, 1u, true_hit, t_ms, seq, &rec);

            if (true_hit) { ig_hit_sum += ig; ig_hit_n += 1ULL; }
            else { ig_emp_sum += ig; ig_emp_n += 1ULL; }

            if (true_hit && rec) r.tp += 1ULL;
            else if (!true_hit && rec) r.fp += 1ULL;
            else if (true_hit && !rec) r.fn += 1ULL;
            else r.tn += 1ULL;
            continue;
        }

        seq += 1ULL;
        const float* zc = emb.data() + static_cast<size_t>(it.id) * V4_DIM;
        if (it.scope_kind_id == 2u) {
            const float* za = (prev_i >= 0) ? (emb.data() + static_cast<size_t>(prev_i) * V4_DIM) : zc;
            sf.observe_epistemic_event(za, zc, it.time_domain_id, 2u, 0.75f, 0.0f, t_ms, seq);
        } else if (prev_i >= 0) {
            const auto& pit = items[static_cast<size_t>(prev_i)];
            if (pit.scope_kind_id == it.scope_kind_id && pit.time_domain_id == it.time_domain_id) {
                const float* zp = emb.data() + static_cast<size_t>(prev_i) * V4_DIM;
                if (it.ledger_state == "resolution") {
                    float pred[V4_DIM]{}, str = 0.0f, cb = 0.0f;
                    bool h = sf.query_interpretation(zp, it.time_domain_id, it.scope_kind_id,
                                                     pred, str, cb, nullptr, false, nullptr);
                    float e = h ? v4_clamp(1.0f - dot256(pred, zc), 0.0f, 2.0f)
                                : v4_clamp(1.0f - dot256(zp, zc), 0.0f, 2.0f);
                    res_err_sum += e;
                    res_err_n += 1ULL;
                }
                const bool is_rev = (it.is_revision != 0u);
                const float rev_sign = (it.ledger_state == "contradiction") ? -1.0f : +1.0f;
                (void)sf.observe_transition(zp, zc, pit.time_domain_id, pit.scope_kind_id,
                                            it.time_domain_id, it.scope_kind_id,
                                            is_rev, rev_sign, t_ms, seq);
            }
        }
        prev_i = static_cast<int>(it.id);
        prev_thread = it.ledger_thread;
        prev_exp_loc = it.expected_loc;
    }

    r.disengagements = sf.stats().native_disengagements;
    r.res_ch_err = res_err_n > 0 ? res_err_sum / static_cast<double>(res_err_n) : 0.0;
    r.mean_ig_hit = ig_hit_n > 0 ? ig_hit_sum / static_cast<double>(ig_hit_n) : 0.0;
    r.mean_ig_empty = ig_emp_n > 0 ? ig_emp_sum / static_cast<double>(ig_emp_n) : 0.0;
    return r;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string corpus_dir = (argc > 1) ? argv[1] : "/mnt/work/v4_scratch/campaign05/corpus";
    std::vector<StoryItem> items;
    std::unordered_map<std::string, std::vector<LookLocation>> locs_by_split;
    if (!load_ledger(corpus_dir + "/storyworld_c05_ledger.json", items, locs_by_split)) return 1;
    uint32_t n = 0;
    std::vector<float> emb;
    if (!load_bin_embeddings(corpus_dir + "/storyworld_c05_mv.bin", n, emb) || n != items.size()) return 1;

    for (const std::string sp : {"train_dev", "holdout_c05"}) {
        const auto& locs = locs_by_split[sp];
        std::printf("\n=== Wave 2 Zero-Oracle Informative Recognition Shootout (%s) ===\n", sp.c_str());
        std::printf("%-24s | %4s | %7s | %5s %5s %5s | %6s/%6s | %4s | %8s\n",
                    "Law / Control", "Inq", "Hit/Opp", "Prec", "Rec", "F1", "IG_Hit", "IG_Emp", "Disg", "ResChErr");
        std::printf("---------------------------------------------------------------------------------------------------\n");
        std::vector<ShootoutRow> rows;
        rows.push_back(run_arm("NO_INQUIRY",            sp, InfoGainLaw::RELEVANCE_NOVELTY, 0.22f, 0, items, emb, locs));
        rows.push_back(run_arm("IG1_RELEV_NOVELTY",     sp, InfoGainLaw::RELEVANCE_NOVELTY, 0.22f, 1, items, emb, locs));
        rows.push_back(run_arm("IG2_LEARNING_PROGRESS", sp, InfoGainLaw::LEARNING_PROGRESS, 0.22f, 1, items, emb, locs));
        rows.push_back(run_arm("IG3_PURE_SURPRISE",     sp, InfoGainLaw::PURE_SURPRISE,     0.35f, 1, items, emb, locs));
        rows.push_back(run_arm("IG0_ORACLE_UPPERBOUND", sp, InfoGainLaw::ORACLE_EXTERNAL,   0.50f, 1, items, emb, locs));
        rows.push_back(run_arm("RANDOM_EQ_IG1",         sp, InfoGainLaw::RELEVANCE_NOVELTY, 0.22f, 2, items, emb, locs));
        rows.push_back(run_arm("REACTIVE_ALWAYS_IG1",   sp, InfoGainLaw::RELEVANCE_NOVELTY, 0.22f, 3, items, emb, locs));

        for (const auto& r : rows) {
            const double prec = (r.tp + r.fp) > 0 ? static_cast<double>(r.tp) / static_cast<double>(r.tp + r.fp) : 0.0;
            const double rec  = (r.tp + r.fn) > 0 ? static_cast<double>(r.tp) / static_cast<double>(r.tp + r.fn) : 0.0;
            const double f1   = (prec + rec) > 0 ? 2.0 * prec * rec / (prec + rec) : 0.0;
            std::printf("%-24s | %4llu | %3llu/%-3llu | %5.3f %5.3f %5.3f | %6.3f/%6.3f | %4llu | %8.4f\n",
                        r.name.c_str(),
                        static_cast<unsigned long long>(r.total_inq),
                        static_cast<unsigned long long>(r.target_hits),
                        static_cast<unsigned long long>(r.target_opps),
                        prec, rec, f1, r.mean_ig_hit, r.mean_ig_empty,
                        static_cast<unsigned long long>(r.disengagements),
                        r.res_ch_err);
        }
    }
    return 0;
}
