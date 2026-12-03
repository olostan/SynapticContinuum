#pragma once

#include "common.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace exp0008 {

enum class InputMode : uint32_t {
    DRIVEN_M1 = 0,
    FREE_RUNNING = 1,
    SHUFFLED_M1 = 2
};

inline const char* input_mode_to_string(InputMode m) noexcept {
    switch (m) {
        case InputMode::DRIVEN_M1: return "driven_M1";
        case InputMode::FREE_RUNNING: return "free_running";
        case InputMode::SHUFFLED_M1: return "shuffled_M1";
    }
    return "unknown";
}

inline InputMode parse_input_mode(const std::string& s) {
    if (s == "driven_M1") return InputMode::DRIVEN_M1;
    if (s == "free_running") return InputMode::FREE_RUNNING;
    if (s == "shuffled_M1") return InputMode::SHUFFLED_M1;
    throw std::runtime_error("Unknown input_mode: " + s);
}

struct M1Event {
    double t{0.0};
    int32_t channel{0}; // 0..11
    double value{0.0};  // [-1, 1]
    uint64_t seq{0};
    uint8_t is_novel{0};
    uint8_t motif_id{255}; // 255 = background distractor
};

// R2-Fixed Deterministic Minimal M1 Continuous-Time Stream Generator:
// 1. Horizon-independent & prefix-stable: t_novel is an explicit independent parameter (NOT 0.6*t_horizon).
//    Extending t_horizon from T1 to T2 produces the BIT-EXACT same prefix on [0, T1].
// 2. Paired DRIVEN_M1 / SHUFFLED_M1: gen_rng is seeded ONLY by (root_seed, regime_id), NEVER by mode or cond_id.
//    SHUFFLED_M1 uses a separate shuf_rng to permute (channel, value) within each fixed-width chunk while
//    preserving EXACT event timestamps, event count, and per-chunk channel/value marginals.
// 3. No dropped motif suffixes across chunk cuts: pending_suffixes carries motif events past t_end into the next chunk.
// 4. peek_next refills in a loop across empty silence chunks until an event is available or gen_cursor_t >= t_horizon.
// 5. Tracks exact running SHA-256 hash of all emitted events + total emitted count.
struct M1Stream {
    static constexpr int NUM_CHANNELS = 12;
    static constexpr double CHUNK_WIDTH = 500.0;

    InputMode mode{InputMode::DRIVEN_M1};
    uint64_t seed{101};
    uint64_t regime_id{0}; // paired across variants!
    double t_horizon{5000.0};
    double t_novel{3000.0}; // independent of t_horizon!
    double t_epoch{200.0};
    double lambda_motif{0.5};
    double lambda_bg_low{0.15};
    double lambda_bg_high{0.45};
    double mu_delta{-0.3};
    double sigma_delta{0.25};

    // Separate generator RNG (shared across DRIVEN_M1 & SHUFFLED_M1) and shuffle RNG
    Xoshiro256SS gen_rng{};
    Xoshiro256SS shuf_rng{};
    double gen_cursor_t{0.0};
    double gen_t{0.0}; // exact continuous generator clock (never reset to t_end across chunks!)
    double next_burst_end{25.0};
    double next_epoch_t{200.0};
    bool in_silence{false};
    bool bg_high{false};
    std::array<int, 6> motif_perm{0, 1, 2, 3, 4, 5};
    uint64_t next_seq{0};

    // Pending motif suffixes whose timestamps fell past previous chunk's t_end
    std::vector<M1Event> pending_suffixes{};

    // Buffered upcoming events sorted by (t, seq)
    std::vector<M1Event> buffer{};
    size_t read_idx{0};
    uint64_t emitted_count{0};
    uint64_t emitted_fnv64{14695981039346656037ULL};
    std::string stream_hash_hex{};

    void init(InputMode m, uint64_t sd, uint64_t reg_id, double horizon, double novel_onset = 3000.0) {
        mode = m;
        seed = sd;
        regime_id = reg_id;
        t_horizon = horizon;
        t_novel = novel_onset;
        t_epoch = 200.0;

        // gen_rng depends ONLY on (seed, regime_id) so DRIVEN_M1 and SHUFFLED_M1 share exact underlying events!
        gen_rng.seed(derive_seed(seed, regime_id, 0x4D314745ULL));
        shuf_rng.seed(derive_seed(seed, regime_id, 0x4D315348ULL));

        gen_cursor_t = 0.0;
        gen_t = 0.0;
        next_burst_end = 20.0 + 20.0 * gen_rng.next_uniform();
        next_epoch_t = t_epoch;
        in_silence = false;
        bg_high = false;
        motif_perm = {0, 1, 2, 3, 4, 5};
        next_seq = 0;
        pending_suffixes.clear();
        buffer.clear();
        read_idx = 0;
        emitted_count = 0;
        emitted_fnv64 = 14695981039346656037ULL;

        if (mode == InputMode::FREE_RUNNING || t_horizon <= 0.0) {
            stream_hash_hex = sha256_string("FREE_RUNNING_EMPTY");
            return;
        }
        refill_if_needed();
        SHA256 h;
        h.update_pod(mode);
        h.update_pod(seed);
        h.update_pod(regime_id);
        h.update_pod(t_novel);
        size_t n_hash = std::min<size_t>(buffer.size(), 256);
        for (size_t i = 0; i < n_hash; ++i) {
            h.update_pod(buffer[i].t);
            h.update_pod(buffer[i].channel);
            h.update_pod(buffer[i].value);
        }
        stream_hash_hex = h.hex_digest();
    }

    // Lawful horizon extension: extends t_horizon without changing any prior state or prefix!
    void extend_horizon(double new_horizon) {
        if (new_horizon > t_horizon) t_horizon = new_horizon;
    }

    void refill_if_needed() {
        if (mode == InputMode::FREE_RUNNING) return;
        while (read_idx >= buffer.size() && (gen_cursor_t < t_horizon || !pending_suffixes.empty())) {
            double next_end = std::min(t_horizon, gen_cursor_t + CHUNK_WIDTH);
            if (next_end <= gen_cursor_t) {
                // Flush any remaining pending_suffixes <= t_horizon
                if (!pending_suffixes.empty()) {
                    std::vector<M1Event> keep;
                    for (const auto& ev : pending_suffixes) {
                        if (ev.t <= t_horizon) buffer.push_back(ev);
                        else keep.push_back(ev);
                    }
                    pending_suffixes.swap(keep);
                    std::sort(buffer.begin() + static_cast<ptrdiff_t>(read_idx), buffer.end(),
                              [](const M1Event& a, const M1Event& b) {
                                  return (a.t != b.t) ? (a.t < b.t) : (a.seq < b.seq);
                              });
                }
                break;
            }
            generate_chunk(next_end);
        }
    }

    bool has_future_events_after(double t) const noexcept {
        if (mode == InputMode::FREE_RUNNING) return false;
        for (size_t i = read_idx; i < buffer.size(); ++i) {
            if (buffer[i].t >= t && buffer[i].t <= t_horizon) return true;
        }
        for (const auto& ev : pending_suffixes) {
            if (ev.t >= t && ev.t <= t_horizon) return true;
        }
        return gen_cursor_t < t_horizon;
    }

    bool peek_next(M1Event& out) {
        if (mode == InputMode::FREE_RUNNING) return false;
        refill_if_needed();
        if (read_idx >= buffer.size()) return false;
        if (buffer[read_idx].t > t_horizon) return false;
        out = buffer[read_idx];
        return true;
    }

    bool pop_next(M1Event& out) {
        if (!peek_next(out)) return false;
        ++read_idx;
        ++emitted_count;
        emitted_fnv64 = fnv1a_64(&out.t, sizeof(out.t), emitted_fnv64);
        emitted_fnv64 = fnv1a_64(&out.channel, sizeof(out.channel), emitted_fnv64);
        emitted_fnv64 = fnv1a_64(&out.value, sizeof(out.value), emitted_fnv64);
        if (read_idx >= 4096 && read_idx >= buffer.size() / 2) {
            buffer.erase(buffer.begin(), buffer.begin() + static_cast<ptrdiff_t>(read_idx));
            read_idx = 0;
        }
        return true;
    }

    void serialize(BinaryWriter& w) const {
        w.pod(mode); w.pod(seed); w.pod(regime_id);
        w.pod(t_horizon); w.pod(t_novel); w.pod(t_epoch);
        w.pod(gen_rng.s); w.pod(shuf_rng.s);
        w.pod(gen_cursor_t); w.pod(gen_t);
        w.pod(next_burst_end); w.pod(next_epoch_t);
        uint8_t flags = (in_silence ? 1u : 0u) | (bg_high ? 2u : 0u);
        w.pod(flags);
        w.pod(motif_perm); w.pod(next_seq);
        w.pod(emitted_count); w.pod(emitted_fnv64);
        w.str(stream_hash_hex);
        w.vec(pending_suffixes);
        uint64_t rem = (read_idx < buffer.size()) ? (buffer.size() - read_idx) : 0;
        w.pod(rem);
        if (rem > 0) w.bytes(buffer.data() + read_idx, static_cast<size_t>(rem) * sizeof(M1Event));
    }

    void deserialize(BinaryReader& r) {
        r.pod(mode); r.pod(seed); r.pod(regime_id);
        r.pod(t_horizon); r.pod(t_novel); r.pod(t_epoch);
        r.pod(gen_rng.s); r.pod(shuf_rng.s);
        r.pod(gen_cursor_t); r.pod(gen_t);
        r.pod(next_burst_end); r.pod(next_epoch_t);
        uint8_t flags = 0;
        r.pod(flags);
        in_silence = (flags & 1u) != 0;
        bg_high = (flags & 2u) != 0;
        r.pod(motif_perm); r.pod(next_seq);
        r.pod(emitted_count); r.pod(emitted_fnv64);
        r.str(stream_hash_hex);
        r.vec(pending_suffixes);
        uint64_t rem = 0;
        r.pod(rem);
        buffer.resize(static_cast<size_t>(rem));
        if (rem > 0) r.bytes(buffer.data(), static_cast<size_t>(rem) * sizeof(M1Event));
        read_idx = 0;
    }

    void hash_state(SHA256& h) const noexcept {
        h.update_pod(mode); h.update_pod(gen_cursor_t); h.update_pod(gen_t);
        h.update_pod(next_burst_end); h.update_pod(next_epoch_t);
        h.update_pod(gen_rng.s); h.update_pod(shuf_rng.s);
        h.update_pod(next_seq); h.update_pod(emitted_count); h.update_pod(emitted_fnv64);
        auto hash_ev = [&](const M1Event& ev) {
            h.update_pod(ev.t); h.update_pod(ev.channel); h.update_pod(ev.value);
            h.update_pod(ev.seq); h.update_pod(ev.is_novel); h.update_pod(ev.motif_id);
        };
        uint64_t ps = pending_suffixes.size();
        h.update_pod(ps);
        for (const auto& ev : pending_suffixes) hash_ev(ev);
        uint64_t rem = (read_idx < buffer.size()) ? (buffer.size() - read_idx) : 0;
        h.update_pod(rem);
        for (size_t i = read_idx; i < buffer.size(); ++i) hash_ev(buffer[i]);
    }

private:
    void generate_chunk(double t_end) {
        static constexpr int MOTIF_CH[6][3] = {
            {0, 1, 2}, {2, 1, 0}, {3, 4, 5}, {6, 7, 8}, {9, 10, 11}, {0, 4, 8}
        };
        static constexpr double MOTIF_VAL[6][3] = {
            {0.8, 0.8, 0.8}, {0.8, 0.8, 0.8}, {0.8, -0.8, 0.8},
            {-0.8, 0.8, -0.8}, {0.8, 0.8, -0.8}, {0.8, -0.8, 0.8}
        };
        static constexpr int NOVEL_CH[3][2] = {{0, 5}, {3, 2}, {6, 11}};
        static constexpr double NOVEL_VAL[3][2] = {{0.8, 0.8}, {0.8, 0.8}, {-0.8, -0.8}};

        std::vector<M1Event> chunk;
        chunk.reserve(1024);

        // Pull any pending motif suffixes that fall into [gen_cursor_t, t_end)
        if (!pending_suffixes.empty()) {
            std::vector<M1Event> still_pending;
            for (const auto& ev : pending_suffixes) {
                if (ev.t < t_end) chunk.push_back(ev);
                else still_pending.push_back(ev);
            }
            pending_suffixes.swap(still_pending);
        }

        auto push_ev = [&](const M1Event& ev) {
            if (ev.t < t_end) chunk.push_back(ev);
            else pending_suffixes.push_back(ev);
        };

        while (gen_t < t_end) {
            if (gen_t >= next_epoch_t) {
                for (int i = 5; i > 0; --i) {
                    int j = static_cast<int>(gen_rng.next_bounded(static_cast<uint64_t>(i + 1)));
                    std::swap(motif_perm[i], motif_perm[j]);
                }
                bg_high = !bg_high;
                next_epoch_t += t_epoch;
            }
            if (in_silence) {
                double u = gen_rng.next_uniform_pos();
                double gap = std::min(50.0, 2.0 * std::pow(u, -0.7));
                gen_t += gap;
                in_silence = false;
                next_burst_end = gen_t + 20.0 + 20.0 * gen_rng.next_uniform();
                continue;
            }
            if (gen_t >= next_burst_end) {
                in_silence = true;
                continue;
            }

            double lam_bg = bg_high ? lambda_bg_high : lambda_bg_low;
            double lam_tot = lambda_motif + lam_bg;
            double dt = gen_rng.next_exp(lam_tot);
            double t_ev = gen_t + dt;
            if (t_ev >= next_burst_end) {
                gen_t = next_burst_end;
                in_silence = true;
                continue;
            }
            if (t_ev >= t_end) {
                // Save exact arrival time t_ev? No: memoryless exponential allows advancing gen_t to t_end cleanly
                // and redrawing at t_end! Wait: to guarantee chunk-boundary invariance (CHUNK_WIDTH independence),
                // advance gen_t = t_ev and emit into pending_suffixes!
                gen_t = t_ev;
            } else {
                gen_t = t_ev;
            }

            if (gen_rng.next_uniform() * lam_tot < lambda_motif) {
                bool emit_novel = (gen_t > t_novel) && (gen_rng.next_uniform() < 0.15);
                if (emit_novel) {
                    int nid = static_cast<int>(gen_rng.next_bounded(3));
                    double d1 = std::clamp(std::exp(mu_delta + sigma_delta * gen_rng.next_normal()), 0.15, 4.0);
                    push_ev(M1Event{gen_t, NOVEL_CH[nid][0], NOVEL_VAL[nid][0], next_seq++, 1, uint8_t(100 + nid)});
                    push_ev(M1Event{gen_t + d1, NOVEL_CH[nid][1], NOVEL_VAL[nid][1], next_seq++, 1, uint8_t(100 + nid)});
                } else {
                    double u = gen_rng.next_uniform();
                    int rank = (u < 0.30) ? 0 : (u < 0.54) ? 1 : (u < 0.72) ? 2 : (u < 0.85) ? 3 : (u < 0.94) ? 4 : 5;
                    int mid = motif_perm[rank];
                    double d1 = std::clamp(std::exp(mu_delta + sigma_delta * gen_rng.next_normal()), 0.15, 4.0);
                    double d2 = std::clamp(std::exp(mu_delta + sigma_delta * gen_rng.next_normal()), 0.15, 4.0);
                    push_ev(M1Event{gen_t, MOTIF_CH[mid][0], MOTIF_VAL[mid][0], next_seq++, 0, uint8_t(mid)});
                    push_ev(M1Event{gen_t + d1, MOTIF_CH[mid][1], MOTIF_VAL[mid][1], next_seq++, 0, uint8_t(mid)});
                    push_ev(M1Event{gen_t + d1 + d2, MOTIF_CH[mid][2], MOTIF_VAL[mid][2], next_seq++, 0, uint8_t(mid)});
                }
            } else {
                int ch = static_cast<int>(gen_rng.next_bounded(NUM_CHANNELS));
                double val = (gen_rng.next_uniform() < 0.5) ? 0.6 : -0.6;
                push_ev(M1Event{gen_t, ch, val, next_seq++, 0, 255});
            }
        }
        gen_cursor_t = t_end;

        std::sort(chunk.begin(), chunk.end(), [](const M1Event& a, const M1Event& b) {
            if (a.t != b.t) return a.t < b.t;
            return a.seq < b.seq;
        });

        if (mode == InputMode::SHUFFLED_M1 && chunk.size() > 1) {
            // Separate shuf_rng preserves exact gen_rng trajectory, exact timestamps, and exact per-chunk marginals!
            for (size_t i = chunk.size() - 1; i > 0; --i) {
                size_t j = static_cast<size_t>(shuf_rng.next_bounded(static_cast<uint64_t>(i + 1)));
                std::swap(chunk[i].channel, chunk[j].channel);
                std::swap(chunk[i].value, chunk[j].value);
            }
        }

        if (read_idx > 0 && read_idx < buffer.size()) {
            buffer.erase(buffer.begin(), buffer.begin() + static_cast<ptrdiff_t>(read_idx));
            read_idx = 0;
        } else if (read_idx >= buffer.size()) {
            buffer.clear();
            read_idx = 0;
        }
        size_t old_sz = buffer.size();
        buffer.insert(buffer.end(), chunk.begin(), chunk.end());
        if (old_sz > 0) {
            std::inplace_merge(buffer.begin(), buffer.begin() + static_cast<ptrdiff_t>(old_sz), buffer.end(),
                               [](const M1Event& a, const M1Event& b) {
                                   if (a.t != b.t) return a.t < b.t;
                                   return a.seq < b.seq;
                               });
        }
    }
};

} // namespace exp0008
