#pragma once
// SynapticContinuum V4 — Campaign 05 Wave 2: Bounded Nonlinguistic LookChannel Organ.
// Loads 256D location anchors and observations from storyworld_c05_ledger.json.
// Strictly nonlinguistic at runtime: Continuum submits a native 256D query vector and
// receives back a raw 256D sensory observation vector with ZERO external correctness signal.

#include "../common/v4_types.hpp"
#include "../runtime/significance_field.hpp"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace v4 {

class LookChannel {
public:
    struct Location {
        std::string loc_id;
        float anchor_256[V4_DIM]{};
        std::unordered_map<std::string, std::vector<float>> obs_by_thread;
    };

    struct ItemContext {
        std::string thread;
        std::string expected_loc;
    };

    bool load(const std::string& ledger_path, const std::string& split_name, bool single_view = false) {
        locs_.clear();
        item_ctx_.clear();
        loaded_ = false;
        std::ifstream f(ledger_path);
        if (!f) return false;
        std::stringstream ss;
        ss << f.rdbuf();
        const std::string s = ss.str();

        const std::string sp = (split_name == "holdout_relation" || split_name == "holdout_c05")
                                   ? "holdout_c05"
                                   : "train_dev";
        const std::string anc_key = single_view ? "anchor_single_256" : "anchor_mv_256";
        const std::string vec_key = single_view ? "single_256" : "mv_256";

        size_t arr_pos = s.find("\"items\": [");
        size_t lk_pos = s.find("\"look_channels\":");
        if (arr_pos == std::string::npos || lk_pos == std::string::npos) return false;

        // Parse item_idx -> (thread, expected_loc) strictly for world simulation & scientist telemetry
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
            const uint32_t id = static_cast<uint32_t>(extract_int(obj, "id", 0));
            item_ctx_[id] = ItemContext{
                extract_str(obj, "ledger_thread"),
                extract_str(obj, "ledger_expected_location"),
            };
            pos = cb + 1;
        }

        size_t sp_pos = s.find("\"" + sp + "\": [", lk_pos);
        if (sp_pos == std::string::npos) return false;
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
            Location loc{};
            loc.loc_id = extract_str(lobj, "loc_id");
            if (!extract_vec256(lobj, anc_key, loc.anchor_256)) { p = cb + 1; continue; }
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
                    if (extract_vec256(sub_obj, vec_key, v.data())) {
                        loc.obs_by_thread[th_key] = std::move(v);
                    }
                    op = sub_cb + 1;
                    while (op < lobj.size() && (lobj[op] == ' ' || lobj[op] == '\n' || lobj[op] == '\r' || lobj[op] == ',')) ++op;
                    if (op < lobj.size() && lobj[op] == '}') break;
                }
            }
            if (!loc.obs_by_thread.empty()) locs_.push_back(std::move(loc));
            p = cb + 1;
        }
        loaded_ = !locs_.empty();
        return loaded_;
    }

    bool loaded() const { return loaded_; }
    size_t size() const { return locs_.size(); }

    bool inspect(const float query_z256[V4_DIM],
                 const SignificanceField& sf,
                 uint32_t current_item_idx,
                 bool random_pick,
                 uint64_t& rng_state,
                 float out_obs_256[V4_DIM],
                 bool& out_scientist_hit) const {
        if (!loaded_ || locs_.empty()) return false;
        size_t chosen = 0u;
        if (random_pick) {
            rng_state = rng_state * 6364136223846793005ULL + 1442695040888963407ULL;
            chosen = static_cast<size_t>((rng_state >> 33) % locs_.size());
        } else {
            float best_s = -1e9f;
            for (size_t i = 0; i < locs_.size(); ++i) {
                const float s = sf.centered_cosine(query_z256, locs_[i].anchor_256, 1u, 1u);
                if (s > best_s) { best_s = s; chosen = i; }
            }
        }
        const auto& loc = locs_[chosen];
        std::string th = "default";
        std::string exp_loc;
        auto it_ctx = item_ctx_.find(current_item_idx);
        if (it_ctx != item_ctx_.end()) {
            if (!it_ctx->second.thread.empty()) th = it_ctx->second.thread;
            exp_loc = it_ctx->second.expected_loc;
        }
        out_scientist_hit = (!exp_loc.empty() && exp_loc != "none" && loc.loc_id == exp_loc);
        auto it_obs = loc.obs_by_thread.find(th);
        if (it_obs == loc.obs_by_thread.end()) it_obs = loc.obs_by_thread.find("default");
        if (it_obs == loc.obs_by_thread.end()) return false;
        std::memcpy(out_obs_256, it_obs->second.data(), sizeof(float) * V4_DIM);
        return true;
    }

private:
    static std::string extract_str(const std::string& obj, const std::string& key) {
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

    static int64_t extract_int(const std::string& obj, const std::string& key, int64_t def) {
        const std::string pat = "\"" + key + "\":";
        size_t p = obj.find(pat);
        if (p == std::string::npos) return def;
        p += pat.size();
        while (p < obj.size() && (obj[p] == ' ' || obj[p] == '\t' || obj[p] == '\n')) ++p;
        if (p >= obj.size()) return def;
        return std::strtoll(obj.c_str() + p, nullptr, 10);
    }

    static bool extract_vec256(const std::string& obj, const std::string& key, float out[V4_DIM]) {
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

    bool loaded_ = false;
    std::vector<Location> locs_;
    std::unordered_map<uint32_t, ItemContext> item_ctx_;
};

}  // namespace v4
