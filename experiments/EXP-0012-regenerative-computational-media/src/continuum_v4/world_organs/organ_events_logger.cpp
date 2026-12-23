#include "organ_events_logger.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace fs = std::filesystem;

namespace v4 {

namespace {

uint64_t now_wall_epoch_ms() {
    auto now = std::chrono::system_clock::now().time_since_epoch();
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::milliseconds>(now).count());
}

void json_escape_append(std::ostringstream& os, const std::string& s) {
    os << '"';
    for (unsigned char c : s) {
        switch (c) {
            case '"':  os << "\\\""; break;
            case '\\': os << "\\\\"; break;
            case '\b': os << "\\b";  break;
            case '\f': os << "\\f";  break;
            case '\n': os << "\\n";  break;
            case '\r': os << "\\r";  break;
            case '\t': os << "\\t";  break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    os << buf;
                } else {
                    os << static_cast<char>(c);
                }
                break;
        }
    }
    os << '"';
}

void json_str_or_null(std::ostringstream& os, const std::string& s) {
    if (s.empty()) os << "null";
    else json_escape_append(os, s);
}

bool needs_explicit_reason(const OrganEventRecord& rec) {
    if (rec.phase == "refusal" || rec.phase == "timeout" || rec.phase == "error") return true;
    return rec.status == "REFUSED" ||
           rec.status == "ERROR_UNKNOWN" ||
           rec.status == "BUSY" ||
           rec.status == "INCOMPATIBLE" ||
           rec.status == "TIMEOUT";
}

void json_lid_or_null(std::ostringstream& os, LogicalId id) {
    if (!id.valid()) {
        os << "null";
    } else {
        os << '"' << id.ns_epoch << ':' << id.local_seq << '"';
    }
}

}  // namespace

OrganEventsLogger::~OrganEventsLogger() {
    stop();
}

bool OrganEventsLogger::configure(const std::string& path,
                                  const std::string& host,
                                  const std::string& run_id,
                                  const std::string& lineage_id,
                                  uint32_t max_total_mb,
                                  bool allow_diagnostic_text) {
    stop();
    if (path.empty()) return false;
    path_ = path;
    host_ = host;
    run_id_ = run_id;
    lineage_id_ = lineage_id;
    const uint64_t capped_mb = std::max<uint64_t>(1u, std::min<uint64_t>(max_total_mb, 256u));
    per_file_cap_bytes_ = (capped_mb * 1024ULL * 1024ULL) / (kRotateFiles + 1u);
    allow_diag_text_ = allow_diagnostic_text;

    std::error_code ec;
    fs::path p(path_);
    if (p.has_parent_path()) fs::create_directories(p.parent_path(), ec);

    stop_flag_.store(false, std::memory_order_relaxed);
    enabled_.store(true, std::memory_order_relaxed);
    worker_ = std::thread(&OrganEventsLogger::writer_loop, this);
    return true;
}

void OrganEventsLogger::stop() {
    if (!enabled_.exchange(false, std::memory_order_relaxed)) return;
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_flag_.store(true, std::memory_order_relaxed);
        cv_.notify_all();
    }
    if (worker_.joinable()) worker_.join();
}

bool OrganEventsLogger::try_emit(OrganEventRecord rec) {
    if (!enabled_.load(std::memory_order_relaxed)) return false;
    if (rec.wall_epoch_ms == 0) rec.wall_epoch_ms = now_wall_epoch_ms();
    if (rec.host.empty()) rec.host = host_;
    if (rec.run_id.empty()) rec.run_id = run_id_;
    if (rec.lineage_id.empty()) rec.lineage_id = lineage_id_;

    // Lock only covers bounded in-memory push (disk I/O and JSON formatting run outside mu_).
    std::lock_guard<std::mutex> lk(mu_);
    if (queue_.size() >= kQueueCap) {
        dropped_.fetch_add(1ULL, std::memory_order_relaxed);
        return false;
    }
    const uint64_t seq = next_seq_.fetch_add(1ULL, std::memory_order_relaxed);
    queue_.emplace_back(seq, std::move(rec));
    cv_.notify_one();
    return true;
}

std::string OrganEventsLogger::format_json_line(uint64_t event_seq,
                                                const OrganEventRecord& rec,
                                                bool allow_diagnostic_text) {
    std::ostringstream os;
    os << "{\"schema\":1"
       << ",\"event_id\":\"ev:" << event_seq << "\""
       << ",\"wall_epoch_ms\":" << rec.wall_epoch_ms
       << ",\"lifetime_ms\":" << rec.lifetime_ms
       << ",\"host\":"; json_str_or_null(os, rec.host);
    os << ",\"run_id\":"; json_str_or_null(os, rec.run_id);
    os << ",\"lineage_id\":"; json_str_or_null(os, rec.lineage_id);
    os << ",\"intent_id\":"; json_lid_or_null(os, rec.intent_id.id);
    os << ",\"wait_generation\":";
    if (rec.has_wait_generation || rec.wait_generation > 0) {
        os << '"' << rec.wait_generation << '"';
    } else {
        os << "null";
    }
    os << ",\"phase\":"; json_escape_append(os, rec.phase);
    os << ",\"capability\":"; json_escape_append(os, rec.capability);
    os << ",\"traj_id\":"; json_lid_or_null(os, rec.traj_id.id);
    os << ",\"source_act_id\":"; json_lid_or_null(os, rec.source_act_id.id);
    os << ",\"result_act_ids\":[";
    for (size_t i = 0; i < rec.result_act_ids.size(); ++i) {
        if (i > 0) os << ',';
        os << '"' << rec.result_act_ids[i].id.ns_epoch << ':' << rec.result_act_ids[i].id.local_seq << '"';
    }
    os << "]";
    os << ",\"group_id\":"; json_lid_or_null(os, rec.group_id.id);
    os << ",\"status\":"; json_escape_append(os, rec.status);
    os << ",\"latency_ms\":";
    if (rec.has_latency_ms && std::isfinite(rec.latency_ms)) {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%.2f", rec.latency_ms);
        os << buf;
    } else {
        os << "null";
    }
    os << ",\"model_profile_fingerprint\":"; json_str_or_null(os, rec.model_profile_fingerprint);
    os << ",\"state_revision\":";
    if (rec.has_state_revision) {
        os << '"' << rec.state_revision << '"';
    } else {
        os << "null";
    }
    os << ",\"provenance\":"; json_escape_append(os, rec.provenance.empty() ? "unknown" : rec.provenance);
    os << ",\"reason\":";
    if (!rec.reason.empty()) {
        json_escape_append(os, rec.reason);
    } else if (needs_explicit_reason(rec)) {
        json_escape_append(os, "unavailable");
    } else {
        os << "null";
    }
    os << ",\"diagnostic_text\":";
    if (allow_diagnostic_text && !rec.diagnostic_text.empty()) {
        json_escape_append(os, rec.diagnostic_text.substr(0, 256));
    } else {
        os << "null";
    }
    os << "}";
    return os.str();
}

void OrganEventsLogger::rotate_if_needed(size_t add_bytes) {
    std::error_code ec;
    if (!fs::exists(path_, ec)) return;
    auto sz = fs::file_size(path_, ec);
    if (ec || sz + add_bytes <= per_file_cap_bytes_) return;

    // Shift .2 -> .3, .1 -> .2, current -> .1
    for (int i = static_cast<int>(kRotateFiles) - 1; i >= 1; --i) {
        fs::path src = path_ + "." + std::to_string(i);
        fs::path dst = path_ + "." + std::to_string(i + 1);
        if (fs::exists(src, ec)) fs::rename(src, dst, ec);
    }
    fs::rename(path_, path_ + ".1", ec);
}

void OrganEventsLogger::writer_loop() {
    while (true) {
        std::vector<std::pair<uint64_t, OrganEventRecord>> batch;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait_for(lk, std::chrono::milliseconds(50), [&]() {
                return stop_flag_.load(std::memory_order_relaxed) || !queue_.empty();
            });
            while (!queue_.empty() && batch.size() < 32u) {
                batch.push_back(std::move(queue_.front()));
                queue_.pop_front();
            }
            if (batch.empty() && stop_flag_.load(std::memory_order_relaxed)) break;
        }
        if (batch.empty()) continue;

        std::string chunk;
        chunk.reserve(batch.size() * 320u);
        for (const auto& item : batch) {
            chunk += format_json_line(item.first, item.second, allow_diag_text_);
            chunk.push_back('\n');
        }
        rotate_if_needed(chunk.size());
        std::ofstream ofs(path_, std::ios::binary | std::ios::app);
        if (ofs) {
            ofs.write(chunk.data(), static_cast<std::streamsize>(chunk.size()));
            ofs.flush();
            emitted_.fetch_add(batch.size(), std::memory_order_relaxed);
        }
    }
}

}  // namespace v4
