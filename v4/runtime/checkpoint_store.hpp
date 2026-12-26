#pragma once
// SynapticContinuum V4 — Atomic 2-root CheckpointStore & Lineage Forking (S3).
// - Atomic publish: tmp.<pid> -> fsync -> rename -> dirsync.
// - Retains 2 valid roots (latest + previous); torn-file fallback to prior valid root.
// - FNV-1a64 + CRC32 checksums on binary payload.
// - Coupled durable {acquired_state, applied_credit_ids, wait_winners} pair.
// - Fresh ns_epoch on restore & fork; real elapsed wall downtime added to lifetime_ms.
// - Write-credit budget tracker (default 5 GB/day = ~3.31 MiB/min).

#include "../common/v4_records.hpp"
#include "assoc_durable.hpp"

#include <cstdint>
#include <mutex>
#include <string>
#include <unordered_set>
#include <vector>

namespace v4 {

struct CheckpointPayload {
    uint32_t schema_version      = 10u;
    uint64_t generation          = 0;
    uint64_t ns_epoch            = 1ULL;
    uint64_t saved_wall_epoch_ms = 0;
    uint64_t lifetime_ms         = 0;
    uint64_t max_public_rel_seq  = 0;
    uint32_t model_version       = 0;
    uint32_t h1_dim              = 0;

    ModulationSnapshot              mod;
    std::vector<uint64_t>           applied_credit_ids;
    std::vector<uint64_t>           wait_winners;        // settled (intent_id hash)
    std::vector<uint64_t>           abandoned_waits;     // abandoned on fork/restore
    std::vector<AssociativeBridge>  a3_bridges;
    std::vector<DispositionStats>   d1_stats;
    std::vector<uint8_t>            opaque_model_blob;   // optional legacy blob
    std::string                     lineage_id;
    std::string                     law_profile;

    // Schema v2 full-fidelity subsystem state blobs
    std::vector<uint8_t>            dev_world_state;
    std::vector<uint8_t>            evidence_matcher_state;
    std::vector<uint8_t>            organ_hub_state;
    std::vector<uint8_t>            model_bank_state;
    std::vector<uint8_t>            sample_store_state;
    std::vector<uint8_t>            slab_store_state;
    std::vector<uint8_t>            trajectory_history_state;
    std::vector<uint8_t>            law_registry_state;
    std::vector<uint8_t>            frontiers_state;
    std::vector<uint8_t>            gc_state;
    std::vector<uint8_t>            e0_state;
    std::vector<uint8_t>            fm_state;

    // Gen-2 (V4C2 / schema v3+) subsystem state blobs
    std::vector<uint8_t>            scope_store_state;
    std::vector<uint8_t>            relation_store_state;
    std::vector<uint8_t>            revision_store_state;
    std::vector<uint8_t>            dev_world_c02_state;

    // Gen-2 (V4C2 / schema v4) acquisition & silence consolidation state blobs
    std::vector<uint8_t>            native_acq_state;
    std::vector<uint8_t>            silence_consol_state;
    std::vector<uint8_t>            activity_silent_state;
    std::vector<uint8_t>            significance_field_state;
};

struct RestoreResult {
    bool              ok                    = false;
    bool              used_previous_fallback = false;
    uint64_t          restored_gen          = 0;
    uint64_t          new_ns_epoch          = 0;
    uint64_t          downtime_elapsed_ms   = 0;
    uint64_t          new_lifetime_ms       = 0;
    std::string       error;
    CheckpointPayload payload;
};

struct CheckpointConfig {
    std::string dir;
    uint64_t    daily_write_cap_bytes = 5000000000ULL;  // 5 GB/day decimal
    uint64_t    burst_cap_bytes       = 64ULL * 1024ULL * 1024ULL;
    uint64_t    min_interval_ms       = 1000ULL;
};

struct CheckpointRetentionInfo {
    bool     has_latest     = false;
    bool     has_prev       = false;
    uint64_t latest_bytes   = 0;
    uint64_t prev_bytes     = 0;
    uint64_t total_bytes    = 0;
    bool     cold_recall_ready = false;
};

class CheckpointStore {
public:
    explicit CheckpointStore(const CheckpointConfig& cfg = CheckpointConfig{});

    // Save an immutable checkpoint generation atomically (rotates latest -> previous).
    // Honors write-credit budget unless force == true.
    bool save(const CheckpointPayload& payload,
              uint64_t now_wall_ms,
              bool force = false,
              std::string* err = nullptr);

    // Load latest valid checkpoint; falls back to previous valid root if latest is torn/corrupt.
    // Assigns a fresh ns_epoch > saved ns_epoch and adds elapsed wall downtime to lifetime_ms.
    RestoreResult restore(uint64_t now_wall_ms) const;

    // Create an isolated lineage fork from a saved checkpoint root:
    // fresh ns_epoch, disjoint credit ledger, ancestor waits moved to abandoned_waits!
    RestoreResult fork_from(const std::string& src_dir,
                            const std::string& dst_dir,
                            const std::string& new_lineage_id,
                            uint64_t now_wall_ms) const;

    // Check/record credit idempotence against coupled applied_credit_ids set.
    static bool is_credit_applied(const std::unordered_set<uint64_t>& applied, uint64_t credit_id);
    static bool apply_credit_once(std::unordered_set<uint64_t>& applied, uint64_t credit_id);

    // Current write-credit status
    uint64_t ckpt_count() const {
        std::lock_guard<std::mutex> lk(meta_mu_);
        return ckpt_count_;
    }
    uint64_t bytes_written() const {
        std::lock_guard<std::mutex> lk(meta_mu_);
        return bytes_written_;
    }
    uint64_t last_generation() const {
        std::lock_guard<std::mutex> lk(meta_mu_);
        return last_gen_;
    }
    uint64_t budget_rejected() const {
        std::lock_guard<std::mutex> lk(meta_mu_);
        return budget_rejected_;
    }
    uint64_t skipped_count() const {
        std::lock_guard<std::mutex> lk(meta_mu_);
        return skipped_count_;
    }
    std::string last_skip_reason() const {
        std::lock_guard<std::mutex> lk(meta_mu_);
        return last_skip_reason_;
    }
    uint64_t failure_count() const {
        std::lock_guard<std::mutex> lk(meta_mu_);
        return failure_count_;
    }
    std::string last_failure_reason() const {
        std::lock_guard<std::mutex> lk(meta_mu_);
        return last_failure_reason_;
    }
    bool last_used_prev_fallback() const {
        std::lock_guard<std::mutex> lk(meta_mu_);
        return last_used_prev_fallback_;
    }
    uint64_t daily_write_cap_bytes() const { return cfg_.daily_write_cap_bytes; }
    uint64_t last_save_wall_ms() const {
        std::lock_guard<std::mutex> lk(meta_mu_);
        return last_save_wall_ms_;
    }
    double   write_rate_bps(uint64_t now_wall_ms) const;
    CheckpointRetentionInfo retention_info() const;
    double   available_write_credits(uint64_t now_wall_ms) const;

    void set_dir(const std::string& dir) { cfg_.dir = dir; }
    const std::string& dir() const { return cfg_.dir; }

private:
    static std::vector<uint8_t> serialize(const CheckpointPayload& p);
    static bool deserialize(const std::vector<uint8_t>& buf, CheckpointPayload& out, std::string* err);
    static bool write_atomic_file(const std::string& path, const uint8_t* data, size_t len, std::string* err);
    static bool read_file_bytes(const std::string& path, std::vector<uint8_t>& out);
    static bool try_load_root(const std::string& path, CheckpointPayload& out, std::string* err);
    double available_write_credits_locked(uint64_t now_wall_ms) const;

    CheckpointConfig cfg_;
    uint64_t         ckpt_count_       = 0;
    uint64_t         bytes_written_    = 0;
    uint64_t         last_gen_         = 0;
    uint64_t         budget_rejected_  = 0;
    uint64_t         skipped_count_    = 0;
    uint64_t         failure_count_    = 0;
    uint64_t         first_save_wall_ms_ = 0;
    uint64_t         last_save_wall_ms_  = 0;
    mutable bool     last_used_prev_fallback_ = false;
    std::string      last_skip_reason_;
    std::string      last_failure_reason_;
    mutable std::mutex meta_mu_;
    mutable double   credits_bytes_    = 0.0;
    mutable uint64_t last_credit_ms_   = 0;
};

}  // namespace v4
