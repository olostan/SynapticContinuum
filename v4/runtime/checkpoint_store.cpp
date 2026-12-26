// SynapticContinuum V4 — Atomic 2-root CheckpointStore & Lineage Forking implementation.

#include "checkpoint_store.hpp"

#include "../common/v4_types.hpp"

#include <algorithm>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <unistd.h>

namespace fs = std::filesystem;

namespace v4 {

namespace {

constexpr uint32_t kCkptMagicV4C2   = 0x56344332u;  // "V4C2"
constexpr uint32_t kCkptMagicV4C1   = 0x56344331u;  // "V4C1" (explicitly rejected)
constexpr uint32_t kCkptMagicLegacy = 0x5634434Bu;  // "V4CK" (explicitly rejected)
constexpr uint32_t kCkptSchemaV4C2  = 13u; // Gen-2 V4C2 + ABI 3 + C06 Wave 4 V4SF v6 (Endo Silence Cascade + Full Ckpt Continuity)

struct CkptHeader {
    uint32_t magic          = kCkptMagicV4C2;
    uint32_t schema_version = kCkptSchemaV4C2;
    uint64_t payload_len    = 0;
    uint64_t fnv1a_64       = 0;
    uint32_t crc32          = 0;
    uint32_t abi_version    = V4_ABI_VERSION;
};

template <typename T>
void append_pod(std::vector<uint8_t>& out, const T& val) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(&val);
    out.insert(out.end(), p, p + sizeof(T));
}

template <typename T>
bool read_pod(const std::vector<uint8_t>& buf, size_t& off, T& out) {
    if (off + sizeof(T) > buf.size()) return false;
    std::memcpy(&out, buf.data() + off, sizeof(T));
    off += sizeof(T);
    return true;
}

void append_str(std::vector<uint8_t>& out, const std::string& s) {
    uint32_t len = static_cast<uint32_t>(s.size());
    append_pod(out, len);
    if (len > 0) out.insert(out.end(), s.begin(), s.end());
}

bool read_str(const std::vector<uint8_t>& buf, size_t& off, std::string& out) {
    uint32_t len = 0;
    if (!read_pod(buf, off, len)) return false;
    if (off + len > buf.size()) return false;
    out.assign(reinterpret_cast<const char*>(buf.data() + off), len);
    off += len;
    return true;
}

template <typename T>
void append_vec(std::vector<uint8_t>& out, const std::vector<T>& v) {
    uint32_t n = static_cast<uint32_t>(v.size());
    append_pod(out, n);
    if (n > 0) {
        const uint8_t* p = reinterpret_cast<const uint8_t*>(v.data());
        out.insert(out.end(), p, p + static_cast<size_t>(n) * sizeof(T));
    }
}

template <typename T>
bool read_vec(const std::vector<uint8_t>& buf, size_t& off, std::vector<T>& out) {
    uint32_t n = 0;
    if (!read_pod(buf, off, n)) return false;
    const size_t bytes = static_cast<size_t>(n) * sizeof(T);
    if (off + bytes > buf.size()) return false;
    out.resize(n);
    if (bytes > 0) std::memcpy(out.data(), buf.data() + off, bytes);
    off += bytes;
    return true;
}

void fsync_dir(const std::string& dir_path) {
    int dfd = ::open(dir_path.c_str(), O_RDONLY | O_DIRECTORY);
    if (dfd >= 0) {
        ::fsync(dfd);
        ::close(dfd);
    }
}

}  // namespace

CheckpointStore::CheckpointStore(const CheckpointConfig& cfg)
    : cfg_(cfg), credits_bytes_(static_cast<double>(cfg.burst_cap_bytes)) {}

std::vector<uint8_t> CheckpointStore::serialize(const CheckpointPayload& p) {
    std::vector<uint8_t> body;
    body.reserve(1024 + p.opaque_model_blob.size());
    append_pod(body, p.schema_version);
    append_pod(body, p.generation);
    append_pod(body, p.ns_epoch);
    append_pod(body, p.saved_wall_epoch_ms);
    append_pod(body, p.lifetime_ms);
    append_pod(body, p.max_public_rel_seq);
    append_pod(body, p.model_version);
    append_pod(body, p.h1_dim);
    append_pod(body, p.mod);
    append_vec(body, p.applied_credit_ids);
    append_vec(body, p.wait_winners);
    append_vec(body, p.abandoned_waits);
    append_vec(body, p.a3_bridges);
    append_vec(body, p.d1_stats);
    append_vec(body, p.opaque_model_blob);
    append_str(body, p.lineage_id);
    append_str(body, p.law_profile);
    if (p.schema_version >= 2u) {
        append_vec(body, p.dev_world_state);
        append_vec(body, p.evidence_matcher_state);
        append_vec(body, p.organ_hub_state);
        append_vec(body, p.model_bank_state);
        append_vec(body, p.sample_store_state);
        append_vec(body, p.slab_store_state);
        append_vec(body, p.trajectory_history_state);
        append_vec(body, p.law_registry_state);
        append_vec(body, p.frontiers_state);
        append_vec(body, p.gc_state);
        append_vec(body, p.e0_state);
        append_vec(body, p.fm_state);
    }
    if (p.schema_version >= kCkptSchemaV4C2) {
        append_vec(body, p.scope_store_state);
        append_vec(body, p.relation_store_state);
        append_vec(body, p.revision_store_state);
        append_vec(body, p.dev_world_c02_state);
        append_vec(body, p.native_acq_state);
        append_vec(body, p.silence_consol_state);
        append_vec(body, p.activity_silent_state);
        append_vec(body, p.significance_field_state);
    }

    CkptHeader hdr;
    hdr.magic = kCkptMagicV4C2;
    hdr.schema_version = p.schema_version;
    hdr.payload_len = static_cast<uint64_t>(body.size());
    hdr.fnv1a_64 = fnv1a64(body.data(), body.size());
    hdr.crc32 = crc32_ieee(body.data(), body.size());
    hdr.abi_version = V4_ABI_VERSION;

    std::vector<uint8_t> full;
    full.reserve(sizeof(CkptHeader) + body.size());
    append_pod(full, hdr);
    full.insert(full.end(), body.begin(), body.end());
    return full;
}

bool CheckpointStore::deserialize(const std::vector<uint8_t>& buf,
                                  CheckpointPayload& out,
                                  std::string* err) {
    if (buf.size() < sizeof(CkptHeader)) {
        if (err) *err = "checkpoint too small";
        return false;
    }
    CkptHeader hdr;
    std::memcpy(&hdr, buf.data(), sizeof(CkptHeader));
    if (hdr.magic == kCkptMagicV4C1 || hdr.magic == kCkptMagicLegacy) {
        if (err) {
            *err = "unsupported legacy checkpoint format (V4C1/V4CK rejected; "
                   "V4C2 with schema_version>=" + std::to_string(kCkptSchemaV4C2) +
                   " and abi_version=" + std::to_string(V4_ABI_VERSION) + " required, no legacy migration)";
        }
        return false;
    }
    if (hdr.magic != kCkptMagicV4C2) {
        if (err) *err = "checkpoint magic mismatch (expected V4C2)";
        return false;
    }
    if (hdr.schema_version < kCkptSchemaV4C2) {
        if (err) {
            *err = "checkpoint schema_version < " + std::to_string(kCkptSchemaV4C2) +
                   " rejected: V4C2 requires schema_version >= " + std::to_string(kCkptSchemaV4C2) +
                   " (got " + std::to_string(hdr.schema_version) + ")";
        }
        return false;
    }
    if (hdr.abi_version != V4_ABI_VERSION) {
        if (err) {
            *err = "checkpoint abi_version mismatch: expected " + std::to_string(V4_ABI_VERSION) +
                   ", got " + std::to_string(hdr.abi_version);
        }
        return false;
    }
    if (sizeof(CkptHeader) + hdr.payload_len != buf.size()) {
        if (err) *err = "checkpoint truncated or length mismatch";
        return false;
    }
    const uint8_t* body_ptr = buf.data() + sizeof(CkptHeader);
    const size_t body_len = static_cast<size_t>(hdr.payload_len);
    if (fnv1a64(body_ptr, body_len) != hdr.fnv1a_64 ||
        crc32_ieee(body_ptr, body_len) != hdr.crc32) {
        if (err) *err = "checkpoint checksum mismatch";
        return false;
    }

    size_t off = sizeof(CkptHeader);
    bool ok = read_pod(buf, off, out.schema_version) &&
              read_pod(buf, off, out.generation) &&
              read_pod(buf, off, out.ns_epoch) &&
              read_pod(buf, off, out.saved_wall_epoch_ms) &&
              read_pod(buf, off, out.lifetime_ms) &&
              read_pod(buf, off, out.max_public_rel_seq) &&
              read_pod(buf, off, out.model_version) &&
              read_pod(buf, off, out.h1_dim) &&
              read_pod(buf, off, out.mod) &&
              read_vec(buf, off, out.applied_credit_ids) &&
              read_vec(buf, off, out.wait_winners) &&
              read_vec(buf, off, out.abandoned_waits) &&
              read_vec(buf, off, out.a3_bridges) &&
              read_vec(buf, off, out.d1_stats) &&
              read_vec(buf, off, out.opaque_model_blob) &&
              read_str(buf, off, out.lineage_id) &&
              read_str(buf, off, out.law_profile);
    if (ok && (out.schema_version < kCkptSchemaV4C2 || out.schema_version != hdr.schema_version)) {
        if (err) {
            *err = "checkpoint payload schema_version rejected: V4C2 requires schema_version >= " +
                   std::to_string(kCkptSchemaV4C2) + " matching header (hdr=" +
                   std::to_string(hdr.schema_version) + ", body=" + std::to_string(out.schema_version) + ")";
        }
        return false;
    }
    if (ok && out.schema_version >= 2u) {
        ok = read_vec(buf, off, out.dev_world_state) &&
             read_vec(buf, off, out.evidence_matcher_state) &&
             read_vec(buf, off, out.organ_hub_state) &&
             read_vec(buf, off, out.model_bank_state) &&
             read_vec(buf, off, out.sample_store_state) &&
             read_vec(buf, off, out.slab_store_state) &&
             read_vec(buf, off, out.trajectory_history_state) &&
             read_vec(buf, off, out.law_registry_state) &&
             read_vec(buf, off, out.frontiers_state) &&
             read_vec(buf, off, out.gc_state) &&
             read_vec(buf, off, out.e0_state) &&
             read_vec(buf, off, out.fm_state);
    }
    if (ok && out.schema_version >= kCkptSchemaV4C2) {
        ok = read_vec(buf, off, out.scope_store_state) &&
             read_vec(buf, off, out.relation_store_state) &&
             read_vec(buf, off, out.revision_store_state) &&
             read_vec(buf, off, out.dev_world_c02_state) &&
             read_vec(buf, off, out.native_acq_state) &&
             read_vec(buf, off, out.silence_consol_state) &&
             read_vec(buf, off, out.activity_silent_state) &&
             read_vec(buf, off, out.significance_field_state);
    }
    if (!ok && err) *err = "checkpoint body parse failed";
    return ok;
}

bool CheckpointStore::write_atomic_file(const std::string& path,
                                        const uint8_t* data,
                                        size_t len,
                                        std::string* err) {
    fs::path p(path);
    std::error_code ec;
    if (p.has_parent_path()) fs::create_directories(p.parent_path(), ec);
    const std::string tmp = path + ".tmp." + std::to_string(static_cast<long>(getpid()));
    int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) {
        if (err) *err = "failed to open temp checkpoint: " + tmp;
        return false;
    }
    size_t written = 0;
    while (written < len) {
        ssize_t n = ::write(fd, data + written, len - written);
        if (n <= 0) {
            ::close(fd);
            ::unlink(tmp.c_str());
            if (err) *err = "checkpoint write failed";
            return false;
        }
        written += static_cast<size_t>(n);
    }
    if (::fsync(fd) != 0) {
        ::close(fd);
        ::unlink(tmp.c_str());
        if (err) *err = "checkpoint fsync failed";
        return false;
    }
    ::close(fd);
    if (::rename(tmp.c_str(), path.c_str()) != 0) {
        ::unlink(tmp.c_str());
        if (err) *err = "checkpoint rename failed";
        return false;
    }
    if (p.has_parent_path()) fsync_dir(p.parent_path().string());
    return true;
}

bool CheckpointStore::read_file_bytes(const std::string& path, std::vector<uint8_t>& out) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;
    out.assign((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    return true;
}

bool CheckpointStore::try_load_root(const std::string& path,
                                    CheckpointPayload& out,
                                    std::string* err) {
    std::vector<uint8_t> bytes;
    if (!read_file_bytes(path, bytes)) {
        if (err) *err = "missing checkpoint file: " + path;
        return false;
    }
    return deserialize(bytes, out, err);
}

double CheckpointStore::available_write_credits_locked(uint64_t now_wall_ms) const {
    if (last_credit_ms_ == 0) {
        last_credit_ms_ = now_wall_ms;
        return credits_bytes_;
    }
    if (now_wall_ms > last_credit_ms_) {
        const double dt_sec = static_cast<double>(now_wall_ms - last_credit_ms_) * 0.001;
        const double rate = static_cast<double>(cfg_.daily_write_cap_bytes) / 86400.0;
        credits_bytes_ = std::min(static_cast<double>(cfg_.burst_cap_bytes),
                                  credits_bytes_ + dt_sec * rate);
        last_credit_ms_ = now_wall_ms;
    }
    return credits_bytes_;
}

double CheckpointStore::available_write_credits(uint64_t now_wall_ms) const {
    std::lock_guard<std::mutex> lk(meta_mu_);
    return available_write_credits_locked(now_wall_ms);
}

bool CheckpointStore::save(const CheckpointPayload& payload,
                           uint64_t now_wall_ms,
                           bool force,
                           std::string* err) {
    if (cfg_.dir.empty()) {
        if (err) *err = "checkpoint dir not configured";
        return false;
    }
    CheckpointPayload copy = payload;
    {
        std::lock_guard<std::mutex> lk(meta_mu_);
        copy.generation = last_gen_ + 1ULL;
    }
    if (copy.saved_wall_epoch_ms == 0) copy.saved_wall_epoch_ms = now_wall_ms;

    auto bytes = serialize(copy);
    if (!force) {
        std::lock_guard<std::mutex> lk(meta_mu_);
        if (available_write_credits_locked(now_wall_ms) < static_cast<double>(bytes.size())) {
            budget_rejected_ += 1ULL;
            const std::string reason = "checkpoint write-credit budget exhausted";
            skipped_count_ += 1ULL;
            last_skip_reason_ = reason;
            if (err) *err = reason;
            return false;
        }
    }

    std::error_code ec;
    fs::create_directories(cfg_.dir, ec);
    if (ec) {
        const std::string reason = "checkpoint mkdir failed: " + ec.message();
        {
            std::lock_guard<std::mutex> lk(meta_mu_);
            failure_count_ += 1ULL;
            last_failure_reason_ = reason;
        }
        if (err) *err = reason;
        return false;
    }
    const std::string latest_path = (fs::path(cfg_.dir) / "ckpt_latest.v4c").string();
    const std::string prev_path   = (fs::path(cfg_.dir) / "ckpt_prev.v4c").string();

    // Rotate previous valid latest -> prev via rename (halves SSD writes!)
    if (fs::exists(latest_path, ec)) {
        CheckpointPayload check;
        if (try_load_root(latest_path, check, nullptr)) {
            std::error_code rec;
            fs::rename(latest_path, prev_path, rec);
            if (rec) {
                std::lock_guard<std::mutex> lk(meta_mu_);
                failure_count_ += 1ULL;
                last_failure_reason_ = "checkpoint rotate rename failed: " + rec.message();
            }
        }
    }
    std::string write_err;
    if (!write_atomic_file(latest_path, bytes.data(), bytes.size(), &write_err)) {
        const std::string reason = write_err.empty() ? "checkpoint write failed" : write_err;
        {
            std::lock_guard<std::mutex> lk(meta_mu_);
            skipped_count_ += 1ULL;
            last_skip_reason_ = reason;
            failure_count_ += 1ULL;
            last_failure_reason_ = reason;
        }
        if (err) *err = reason;
        return false;
    }

    {
        std::lock_guard<std::mutex> lk(meta_mu_);
        credits_bytes_ = std::max(0.0, available_write_credits_locked(now_wall_ms) - static_cast<double>(bytes.size()));
        last_gen_ = copy.generation;
        ckpt_count_ += 1ULL;
        bytes_written_ += static_cast<uint64_t>(bytes.size());
        if (first_save_wall_ms_ == 0) first_save_wall_ms_ = now_wall_ms;
        last_save_wall_ms_ = now_wall_ms;
    }
    return true;
}

RestoreResult CheckpointStore::restore(uint64_t now_wall_ms) const {
    RestoreResult res;
    if (cfg_.dir.empty()) {
        res.error = "checkpoint dir not configured";
        return res;
    }
    const std::string latest_path = (fs::path(cfg_.dir) / "ckpt_latest.v4c").string();
    const std::string prev_path   = (fs::path(cfg_.dir) / "ckpt_prev.v4c").string();

    std::string e1, e2;
    if (try_load_root(latest_path, res.payload, &e1)) {
        res.ok = true;
        res.used_previous_fallback = false;
    } else if (try_load_root(prev_path, res.payload, &e2)) {
        res.ok = true;
        res.used_previous_fallback = true;
    } else {
        res.error = "both roots invalid (latest: " + e1 + "; prev: " + e2 + ")";
        return res;
    }
    {
        std::lock_guard<std::mutex> lk(meta_mu_);
        last_used_prev_fallback_ = res.used_previous_fallback;
    }

    res.restored_gen = res.payload.generation;
    // Fresh ns_epoch on restore (never reuse old namespace!)
    res.new_ns_epoch = res.payload.ns_epoch + 1000ULL;
    // Real elapsed downtime added to lifetime_ms (never regress on clock skew!)
    if (now_wall_ms > res.payload.saved_wall_epoch_ms) {
        res.downtime_elapsed_ms = now_wall_ms - res.payload.saved_wall_epoch_ms;
    }
    res.new_lifetime_ms = res.payload.lifetime_ms + res.downtime_elapsed_ms;
    return res;
}

RestoreResult CheckpointStore::fork_from(const std::string& src_dir,
                                         const std::string& dst_dir,
                                         const std::string& new_lineage_id,
                                         uint64_t now_wall_ms) const {
    CheckpointConfig src_cfg = cfg_;
    src_cfg.dir = src_dir;
    CheckpointStore src_store(src_cfg);
    RestoreResult r = src_store.restore(now_wall_ms);
    if (!r.ok) return r;

    // Disjoint lineage namespace, fresh ns_epoch, abandon inherited waits!
    CheckpointPayload forked = r.payload;
    forked.ns_epoch = r.new_ns_epoch + 10000ULL;
    forked.lineage_id = new_lineage_id;
    forked.lifetime_ms = r.new_lifetime_ms;
    forked.saved_wall_epoch_ms = now_wall_ms;
    for (uint64_t w : forked.wait_winners) forked.abandoned_waits.push_back(w);
    forked.wait_winners.clear();

    CheckpointConfig dst_cfg = cfg_;
    dst_cfg.dir = dst_dir;
    CheckpointStore dst_store(dst_cfg);
    std::string err;
    if (!dst_store.save(forked, now_wall_ms, true, &err)) {
        r.ok = false;
        r.error = err;
        return r;
    }
    r.payload = forked;
    r.new_ns_epoch = forked.ns_epoch;
    return r;
}

bool CheckpointStore::is_credit_applied(const std::unordered_set<uint64_t>& applied,
                                        uint64_t credit_id) {
    return applied.find(credit_id) != applied.end();
}

bool CheckpointStore::apply_credit_once(std::unordered_set<uint64_t>& applied,
                                        uint64_t credit_id) {
    return applied.insert(credit_id).second;
}

double CheckpointStore::write_rate_bps(uint64_t now_wall_ms) const {
    std::lock_guard<std::mutex> lk(meta_mu_);
    if (bytes_written_ == 0 || first_save_wall_ms_ == 0 || now_wall_ms <= first_save_wall_ms_) {
        return 0.0;
    }
    const double elapsed_sec = static_cast<double>(now_wall_ms - first_save_wall_ms_) * 0.001;
    if (elapsed_sec <= 0.0) return 0.0;
    return static_cast<double>(bytes_written_) / elapsed_sec;
}

CheckpointRetentionInfo CheckpointStore::retention_info() const {
    CheckpointRetentionInfo info;
    if (cfg_.dir.empty()) return info;
    std::error_code ec;
    const fs::path latest_p = fs::path(cfg_.dir) / "ckpt_latest.v4c";
    const fs::path prev_p   = fs::path(cfg_.dir) / "ckpt_prev.v4c";
    if (fs::exists(latest_p, ec) && !ec) {
        uint64_t sz = fs::file_size(latest_p, ec);
        if (!ec) {
            info.has_latest = true;
            info.latest_bytes = sz;
        }
    }
    ec.clear();
    if (fs::exists(prev_p, ec) && !ec) {
        uint64_t sz = fs::file_size(prev_p, ec);
        if (!ec) {
            info.has_prev = true;
            info.prev_bytes = sz;
        }
    }
    info.total_bytes = info.latest_bytes + info.prev_bytes;
    info.cold_recall_ready = info.has_latest || info.has_prev;
    return info;
}

}  // namespace v4
