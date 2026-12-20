#pragma once
// SynapticContinuum V4 — External read-only Semantic Microscope (Wave B2, [V03]).
// Zero cost when interval_ms == 0. Loads EG2 anchor exemplars once when enabled
// and writes bounded rotating microscope_samples.jsonl (max 256 lines / 4 MiB).

#include "../common/v4_geometry.hpp"
#include "../common/v4_records.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace v4 {

struct MicroscopeSample {
    uint64_t    lifetime_ms        = 0;
    bool        in_silence         = false;
    ActId       act_id;
    TrajId      traj_id;
    ActId       parents[V4_P1_MAX_CANDS];
    GroupId     group_id;
    OccRole     role               = OccRole::IMAGINED;
    ProfileId   profile_id;
    uint32_t    model_version      = 0;
    uint32_t    h_version          = 0;
    uint32_t    context_contributors = 0;
    float       primary_z[V4_DIM]{};
    bool        has_alt            = false;
    float       alt_z[V4_DIM]{};
    float       matched_obs_cos_err = -1.0f;
    float       mod_m[V4_M_DIM]{};
    std::string active_law_weights;
};

class SemanticMicroscope {
public:
    static constexpr size_t   kMaxLines = 256u;
    static constexpr uint64_t kMaxBytes = 4ULL * 1024ULL * 1024ULL;

    SemanticMicroscope() = default;

    bool configure(const std::string& output_path,
                   uint64_t interval_ms,
                   const std::string& fixture_path,
                   const std::string& manifest_path,
                   const GeometryProfile& geom);

    bool enabled() const { return interval_ms_ > 0 && !output_path_.empty(); }
    bool should_sample(uint64_t lifetime_ms) const;
    void emit_sample(const MicroscopeSample& sample);
    uint64_t samples_written() const { return samples_written_; }

private:
    void load_manifest_labels(const std::string& manifest_path);
    std::string format_top3_anchors_json(const float z[V4_DIM]) const;
    void rotate_if_needed();

    std::string              output_path_;
    uint64_t                 interval_ms_     = 0;
    uint64_t                 last_sample_ms_  = 0;
    uint64_t                 samples_written_ = 0;
    uint64_t                 bytes_written_   = 0;
    GeometryFixture          anchors_;
    std::vector<std::string> anchor_labels_;
};

}  // namespace v4
