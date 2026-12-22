#pragma once
// SynapticContinuum V4 — Off-hot-path bounded rotating organ_events.jsonl writer (schema=1).
// All IDs and wait_generation are serialized as exact strings to prevent JS precision loss.
// Emits "resume" ONLY after confirmed native publication & wait commit.

#include "../common/v4_types.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace v4 {

struct OrganEventRecord {
    uint64_t                 wall_epoch_ms = 0;
    uint64_t                 lifetime_ms   = 0;
    std::string              host;
    std::string              run_id;
    std::string              lineage_id;
    IntentId                 intent_id;
    uint64_t                 wait_generation = 0;
    bool                     has_wait_generation = false;
    std::string              phase;       // dispatch|wait|response|resume|refusal|timeout|late|feedback|error
    std::string              capability;  // episodic_ro|semantic_external
    TrajId                   traj_id;
    ActId                    source_act_id;
    std::vector<ActId>       result_act_ids;
    GroupId                  group_id;
    std::string              status;      // OK|TIMEOUT|REFUSED|INCOMPATIBLE|BUSY|ERROR_UNKNOWN|PENDING|QUEUED|APPLIED|DROPPED|LATE|ACCEPTED|REJECTED
    bool                     has_latency_ms = false;
    double                   latency_ms     = 0.0;
    std::string              model_profile_fingerprint;
    bool                     has_state_revision = false;
    uint64_t                 state_revision     = 0;
    std::string              provenance;  // derived_shared|episodic_ro|episodic_hint_influenced|native|unknown
    std::string              reason;
    std::string              diagnostic_text;  // opt-in only; never secrets/full prompts
};

class OrganEventsLogger {
public:
    static constexpr size_t kQueueCap = 256u;
    static constexpr uint32_t kRotateFiles = 3u;

    OrganEventsLogger() = default;
    ~OrganEventsLogger();

    OrganEventsLogger(const OrganEventsLogger&) = delete;
    OrganEventsLogger& operator=(const OrganEventsLogger&) = delete;

    bool configure(const std::string& path,
                   const std::string& host,
                   const std::string& run_id,
                   const std::string& lineage_id,
                   uint32_t max_total_mb = 32u,
                   bool allow_diagnostic_text = false);

    void stop();
    bool enabled() const { return enabled_.load(std::memory_order_relaxed); }

    // Non-blocking enqueue off hot path; drops cleanly on full queue.
    bool try_emit(OrganEventRecord rec);

    uint64_t emitted_count() const { return emitted_.load(std::memory_order_relaxed); }
    uint64_t dropped_count() const { return dropped_.load(std::memory_order_relaxed); }

    static std::string format_json_line(uint64_t event_seq,
                                        const OrganEventRecord& rec,
                                        bool allow_diagnostic_text);

private:
    void writer_loop();
    void rotate_if_needed(size_t add_bytes);

    std::atomic<bool>       enabled_{false};
    std::atomic<bool>       stop_flag_{false};
    std::atomic<uint64_t>   next_seq_{1ULL};
    std::atomic<uint64_t>   emitted_{0ULL};
    std::atomic<uint64_t>   dropped_{0ULL};

    std::string             path_;
    std::string             host_;
    std::string             run_id_;
    std::string             lineage_id_;
    uint64_t                per_file_cap_bytes_ = 8ULL * 1024ULL * 1024ULL;
    bool                    allow_diag_text_ = false;

    std::mutex              mu_;
    std::condition_variable cv_;
    std::deque<std::pair<uint64_t, OrganEventRecord>> queue_;
    std::thread             worker_;
};

}  // namespace v4
