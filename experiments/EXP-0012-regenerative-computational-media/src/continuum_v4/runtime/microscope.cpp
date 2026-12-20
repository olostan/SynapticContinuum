// SynapticContinuum V4 — External read-only Semantic Microscope implementation.

#include "microscope.hpp"

#include "../common/v4_math_hd.hpp"

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace fs = std::filesystem;

namespace v4 {

namespace {

std::string esc_json(const std::string& in) {
    std::string out;
    out.reserve(in.size());
    for (char c : in) {
        if (c == '"' || c == '\\') { out.push_back('\\'); out.push_back(c); }
        else if (c == '\n' || c == '\r') out.push_back(' ');
        else out.push_back(c);
    }
    return out;
}

const char* role_str(OccRole r) {
    switch (r) {
        case OccRole::OBSERVED_REPORT: return "OBSERVED_REPORT";
        case OccRole::IMAGINED:        return "IMAGINED";
        case OccRole::RECALLED:        return "RECALLED";
        case OccRole::INTENT_SELF:     return "INTENT_SELF";
        case OccRole::OTHER:           return "OTHER";
    }
    return "OTHER";
}

}  // namespace

void SemanticMicroscope::load_manifest_labels(const std::string& manifest_path) {
    anchor_labels_.clear();
    if (manifest_path.empty()) return;
    std::ifstream ifs(manifest_path);
    if (!ifs) return;
    std::string line;
    while (std::getline(ifs, line)) {
        auto pos = line.find("\"text\"");
        if (pos == std::string::npos) continue;
        pos = line.find(':', pos);
        if (pos == std::string::npos) continue;
        auto q1 = line.find('"', pos + 1);
        if (q1 == std::string::npos) continue;
        auto q2 = line.find('"', q1 + 1);
        if (q2 == std::string::npos) continue;
        anchor_labels_.push_back(line.substr(q1 + 1, q2 - q1 - 1));
    }
}

bool SemanticMicroscope::configure(const std::string& output_path,
                                   uint64_t interval_ms,
                                   const std::string& fixture_path,
                                   const std::string& manifest_path,
                                   const GeometryProfile& geom) {
    output_path_ = output_path;
    interval_ms_ = interval_ms;
    last_sample_ms_ = 0;
    samples_written_ = 0;
    bytes_written_ = 0;
    if (!enabled()) return true;

    if (!fixture_path.empty()) {
        std::string err;
        (void)load_geometry_fixture(fixture_path, geom, anchors_, &err);
    }
    load_manifest_labels(manifest_path);
    return true;
}

bool SemanticMicroscope::should_sample(uint64_t lifetime_ms) const {
    if (!enabled()) return false;
    return (last_sample_ms_ == 0) || (lifetime_ms >= last_sample_ms_ + interval_ms_);
}

std::string SemanticMicroscope::format_top3_anchors_json(const float z[V4_DIM]) const {
    if (anchors_.n_items == 0) return "[]";
    struct Scored { uint32_t idx; float cos_sim; };
    std::vector<Scored> all;
    all.reserve(anchors_.n_items);
    for (uint32_t i = 0; i < anchors_.n_items; ++i) {
        const float* av = anchors_.vectors_256.data() + static_cast<size_t>(i) * V4_DIM;
        all.push_back(Scored{i, v4_vec_dot(z, av, V4_DIM)});
    }
    const size_t k = std::min<size_t>(3u, all.size());
    std::partial_sort(all.begin(), all.begin() + static_cast<ptrdiff_t>(k), all.end(),
                      [](const Scored& a, const Scored& b) { return a.cos_sim > b.cos_sim; });
    std::ostringstream os;
    os << "[";
    for (size_t i = 0; i < k; ++i) {
        if (i > 0) os << ",";
        const uint32_t idx = all[i].idx;
        const std::string lbl = (idx < anchor_labels_.size()) ? anchor_labels_[idx] : ("anchor_" + std::to_string(idx));
        os << "{\"idx\":" << idx << ",\"cos\":" << all[i].cos_sim
           << ",\"label\":\"" << esc_json(lbl) << "\"}";
    }
    os << "]";
    return os.str();
}

void SemanticMicroscope::rotate_if_needed() {
    if (samples_written_ >= kMaxLines || bytes_written_ >= kMaxBytes) {
        std::error_code ec;
        fs::rename(output_path_, output_path_ + ".1", ec);
        samples_written_ = 0;
        bytes_written_ = 0;
    }
}

void SemanticMicroscope::emit_sample(const MicroscopeSample& s) {
    if (!enabled()) return;
    last_sample_ms_ = s.lifetime_ms;
    rotate_if_needed();

    const uint64_t wall_epoch_ms = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count());
    std::ostringstream os;
    os << "{\"wall_epoch_ms\":" << wall_epoch_ms
       << ",\"lifetime_ms\":" << s.lifetime_ms
       << ",\"in_silence\":" << (s.in_silence ? "true" : "false")
       << ",\"act_id\":\"" << s.act_id.id.ns_epoch << ":" << s.act_id.id.local_seq << "\""
       << ",\"traj_id\":\"" << s.traj_id.id.ns_epoch << ":" << s.traj_id.id.local_seq << "\""
       << ",\"group_id\":\"" << s.group_id.id.ns_epoch << ":" << s.group_id.id.local_seq << "\""
       << ",\"role\":\"" << role_str(s.role) << "\""
       << ",\"profile_id\":" << s.profile_id.id.local_seq
       << ",\"model_version\":" << s.model_version
       << ",\"h_version\":" << s.h_version
       << ",\"context_contributors\":" << s.context_contributors
       << ",\"has_alt\":" << (s.has_alt ? "true" : "false")
       << ",\"matched_obs_cos_err\":" << s.matched_obs_cos_err
       << ",\"parents\":[";
    bool first_p = true;
    for (uint32_t i = 0; i < V4_P1_MAX_CANDS; ++i) {
        if (!s.parents[i].valid()) continue;
        if (!first_p) os << ",";
        first_p = false;
        os << "\"" << s.parents[i].id.ns_epoch << ":" << s.parents[i].id.local_seq << "\"";
    }
    os << "],\"mod_m\":[";
    for (uint32_t i = 0; i < V4_M_DIM; ++i) {
        if (i > 0) os << ",";
        os << s.mod_m[i];
    }
    os << "],\"active_law_weights\":\"" << esc_json(s.active_law_weights)
       << "\",\"external_approx_anchor_only\":true"
       << ",\"top3_anchors\":" << format_top3_anchors_json(s.primary_z);
    if (s.has_alt) {
        os << ",\"alt_top3_anchors\":" << format_top3_anchors_json(s.alt_z);
    }
    os << "}\n";

    const std::string line = os.str();
    std::ofstream ofs(output_path_, std::ios::app);
    if (ofs) {
        ofs.write(line.data(), static_cast<std::streamsize>(line.size()));
        samples_written_ += 1ULL;
        bytes_written_ += static_cast<uint64_t>(line.size());
    }
}

}  // namespace v4
