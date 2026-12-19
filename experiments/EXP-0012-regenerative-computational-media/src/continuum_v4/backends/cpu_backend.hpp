#pragma once
// SynapticContinuum V4 — CPU reference oracle backend & deterministic virtual-clock scheduler.
// Exact reference implementation of IBatchBackend calling common/v4_math_hd.hpp directly.

#include "backend_iface.hpp"

#include <cstdint>
#include <memory>
#include <queue>
#include <vector>

namespace v4 {

// Factory exported to Makefile / v4_s0_probe / v4_suite / continuum_v4_run.
std::unique_ptr<IBatchBackend> create_cpu_backend();

// Deterministic virtual-clock debug scheduler (03-RUNTIME-LIFETIME.md §7).
// Used only for targeted mechanics/cut/credit/timing tests — never a live global tick.
struct ScheduledHeadEvent {
    uint64_t due_ms   = 0;
    uint64_t seq      = 0;
    uint32_t head_idx = 0;

    bool operator>(const ScheduledHeadEvent& o) const {
        if (due_ms != o.due_ms) return due_ms > o.due_ms;
        return seq > o.seq;
    }
};

class VirtualClockScheduler {
public:
    void reset(uint64_t start_ms = 0) {
        now_ms_ = start_ms;
        next_seq_ = 1;
        while (!pq_.empty()) pq_.pop();
    }

    uint64_t now_ms() const { return now_ms_; }
    bool empty() const { return pq_.empty(); }
    size_t pending_count() const { return pq_.size(); }

    void schedule(uint32_t head_idx, uint64_t due_ms) {
        pq_.push(ScheduledHeadEvent{due_ms, next_seq_++, head_idx});
    }

    // Pop all events with due_ms <= target_ms (advances virtual clock to target_ms).
    std::vector<uint32_t> pop_due_up_to(uint64_t target_ms, uint32_t max_count = 0) {
        if (target_ms > now_ms_) now_ms_ = target_ms;
        std::vector<uint32_t> out;
        while (!pq_.empty() && pq_.top().due_ms <= now_ms_) {
            if (max_count > 0 && out.size() >= max_count) break;
            out.push_back(pq_.top().head_idx);
            pq_.pop();
        }
        return out;
    }

    // Advance virtual clock to the earliest pending event and pop all tied at that ms.
    std::vector<uint32_t> pop_next_batch(uint32_t max_count = 0) {
        if (pq_.empty()) return {};
        return pop_due_up_to(pq_.top().due_ms, max_count);
    }

private:
    uint64_t now_ms_   = 0;
    uint64_t next_seq_ = 1;
    std::priority_queue<ScheduledHeadEvent,
                        std::vector<ScheduledHeadEvent>,
                        std::greater<ScheduledHeadEvent>> pq_;
};

}  // namespace v4
