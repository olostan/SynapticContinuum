#pragma once

#include "common.hpp"
#include <array>
#include <cmath>
#include <cstdint>
#include <queue>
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

// Deterministic minimal M1 continuous-time stream generator.
// Pre-generates in chunks or up to horizon T_horizon, fully serializable for exact restart parity.
struct M1Stream {
    static constexpr int NUM_CHANNELS = 12;

    InputMode mode{InputMode::DRIVEN_M1};
    uint64_t seed{101};
    uint64_t stream_id{0};
    double t_horizon{5000.0};
    double t_novel{3000.0};
    double t_epoch{200.0};
    double lambda_motif{0.5};
    double lambda_bg_low{0.15};
    double lambda_bg_high{0.45};
    double mu_delta{-0.3};
    double sigma_delta{0.25};

    // State for deterministic chunked generation
    Xoshiro256SS rng{};
    double gen_cursor_t{0.0};
    double next_burst_end{25.0};
    double next_epoch_t{200.0};
    bool in_silence{false};
    bool bg_high{false};
    std::array<int, 6> motif_perm{0, 1, 2, 3, 4, 5};
    uint64_t next_seq{0};

    // Buffered upcoming events sorted by (t, seq)
    std::vector<M1Event> buffer{};
    size_t read_idx{0};
    std::string stream_hash_hex{};

    void init(InputMode m, uint64_t sd, uint64_t sid, double horizon) {
        mode = m;
        seed = sd;
        stream_id = sid;
        t_horizon = horizon;
        t_novel = 0.6 * horizon;
        t_epoch = 200.0;
        rng.seed(derive_seed(seed, static_cast<uint64_t>(mode), 0x4D310000ULL + stream_id));
        gen_cursor_t = 0.0;
        next_burst_end = 20.0 + 20.0 * rng.next_uniform();
        next_epoch_t = t_epoch;
        in_silence = false;
        bg_high = false;
        motif_perm = {0, 1, 2, 3, 4, 5};
        next_seq = 0;
        buffer.clear();
        read_idx = 0;

        if (mode == InputMode::FREE_RUNNING || t_horizon <= 0.0) {
            stream_hash_hex = sha256_string("FREE_RUNNING_EMPTY");
            return;
        }
        generate_up_to(std::min(t_horizon, 500.0));
        // Compute deterministic prefix hash of initial config + first chunk
        SHA256 h;
        h.update_pod(mode);
        h.update_pod(seed);
        h.update_pod(stream_id);
        h.update_pod(t_horizon);
        size_t n_hash = std::min<size_t>(buffer.size(), 256);
        for (size_t i = 0; i < n_hash; ++i) {
            h.update_pod(buffer[i].t);
            h.update_pod(buffer[i].channel);
            h.update_pod(buffer[i].value);
        }
        stream_hash_hex = h.hex_digest();
    }

    void ensure_buffer(double t_needed) {
        if (mode == InputMode::FREE_RUNNING) return;
        if (read_idx < buffer.size()) return;
        if (gen_cursor_t >= t_horizon) return;
        double target = std::min(t_horizon, std::max(t_needed + 100.0, gen_cursor_t + 500.0));
        generate_up_to(target);
    }

    bool has_future_events_after(double t) const noexcept {
        if (mode == InputMode::FREE_RUNNING) return false;
        if (read_idx < buffer.size()) {
            // Check if any buffered event has t >= current t
            for (size_t i = read_idx; i < buffer.size(); ++i) {
                if (buffer[i].t >= t) return true;
            }
        }
        return gen_cursor_t < t_horizon;
    }

    bool peek_next(M1Event& out) {
        if (mode == InputMode::FREE_RUNNING) return false;
        if (read_idx >= buffer.size()) {
            if (gen_cursor_t >= t_horizon) return false;
            generate_up_to(std::min(t_horizon, gen_cursor_t + 500.0));
        }
        if (read_idx >= buffer.size()) return false;
        out = buffer[read_idx];
        return true;
    }

    bool pop_next(M1Event& out) {
        if (!peek_next(out)) return false;
        ++read_idx;
        if (read_idx >= 4096 && read_idx >= buffer.size() / 2) {
            buffer.erase(buffer.begin(), buffer.begin() + static_cast<ptrdiff_t>(read_idx));
            read_idx = 0;
        }
        return true;
    }

    void serialize(BinaryWriter& w) const {
        w.pod(mode);
        w.pod(seed);
        w.pod(stream_id);
        w.pod(t_horizon);
        w.pod(t_novel);
        w.pod(t_epoch);
        w.pod(rng.s);
        w.pod(gen_cursor_t);
        w.pod(next_burst_end);
        w.pod(next_epoch_t);
        uint8_t flags = (in_silence ? 1u : 0u) | (bg_high ? 2u : 0u);
        w.pod(flags);
        w.pod(motif_perm);
        w.pod(next_seq);
        w.str(stream_hash_hex);
        uint64_t rem = (read_idx < buffer.size()) ? (buffer.size() - read_idx) : 0;
        w.pod(rem);
        if (rem > 0) {
            w.bytes(buffer.data() + read_idx, static_cast<size_t>(rem) * sizeof(M1Event));
        }
    }

    void deserialize(BinaryReader& r) {
        r.pod(mode);
        r.pod(seed);
        r.pod(stream_id);
        r.pod(t_horizon);
        r.pod(t_novel);
        r.pod(t_epoch);
        r.pod(rng.s);
        r.pod(gen_cursor_t);
        r.pod(next_burst_end);
        r.pod(next_epoch_t);
        uint8_t flags = 0;
        r.pod(flags);
        in_silence = (flags & 1u) != 0;
        bg_high = (flags & 2u) != 0;
        r.pod(motif_perm);
        r.pod(next_seq);
        r.str(stream_hash_hex);
        uint64_t rem = 0;
        r.pod(rem);
        buffer.resize(static_cast<size_t>(rem));
        if (rem > 0) {
            r.bytes(buffer.data(), static_cast<size_t>(rem) * sizeof(M1Event));
        }
        read_idx = 0;
    }

    void hash_state(SHA256& h) const noexcept {
        h.update_pod(mode);
        h.update_pod(gen_cursor_t);
        h.update_pod(next_burst_end);
        h.update_pod(next_epoch_t);
        h.update_pod(rng.s);
        h.update_pod(next_seq);
        uint64_t rem = (read_idx < buffer.size()) ? (buffer.size() - read_idx) : 0;
        h.update_pod(rem);
        if (rem > 0) {
            h.update(buffer.data() + read_idx, static_cast<size_t>(rem) * sizeof(M1Event));
        }
    }

private:
    void generate_up_to(double t_end) {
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

        double t = gen_cursor_t;
        while (t < t_end) {
            if (t >= next_epoch_t) {
                // Unannounced regime shift: permute motif probabilities and toggle bg rate
                for (int i = 5; i > 0; --i) {
                    int j = static_cast<int>(rng.next_bounded(static_cast<uint64_t>(i + 1)));
                    std::swap(motif_perm[i], motif_perm[j]);
                }
                bg_high = !bg_high;
                next_epoch_t += t_epoch;
            }
            if (in_silence) {
                // Heavy-tailed silence gap in [2.0, 50.0]
                double u = rng.next_uniform_pos();
                double gap = std::min(50.0, 2.0 * std::pow(u, -0.7));
                t += gap;
                in_silence = false;
                next_burst_end = t + 20.0 + 20.0 * rng.next_uniform();
                continue;
            }
            if (t >= next_burst_end) {
                in_silence = true;
                continue;
            }

            double lam_bg = bg_high ? lambda_bg_high : lambda_bg_low;
            double lam_tot = lambda_motif + lam_bg;
            double dt = rng.next_exp(lam_tot);
            t += dt;
            if (t >= t_end || t >= next_burst_end) continue;

            if (rng.next_uniform() * lam_tot < lambda_motif) {
                // Emit a compositional motif (or held-out novel pair after t_novel)
                bool emit_novel = (t > t_novel) && (rng.next_uniform() < 0.15);
                if (emit_novel) {
                    int nid = static_cast<int>(rng.next_bounded(3));
                    double d1 = std::exp(mu_delta + sigma_delta * rng.next_normal());
                    d1 = std::clamp(d1, 0.15, 4.0);
                    chunk.push_back(M1Event{t, NOVEL_CH[nid][0], NOVEL_VAL[nid][0], next_seq++, 1, uint8_t(100 + nid)});
                    if (t + d1 < t_end && t + d1 < t_horizon) {
                        chunk.push_back(M1Event{t + d1, NOVEL_CH[nid][1], NOVEL_VAL[nid][1], next_seq++, 1, uint8_t(100 + nid)});
                    }
                } else {
                    // Skewed motif selection via motif_perm
                    double u = rng.next_uniform();
                    int rank = (u < 0.30) ? 0 : (u < 0.54) ? 1 : (u < 0.72) ? 2 : (u < 0.85) ? 3 : (u < 0.94) ? 4 : 5;
                    int mid = motif_perm[rank];
                    double d1 = std::clamp(std::exp(mu_delta + sigma_delta * rng.next_normal()), 0.15, 4.0);
                    double d2 = std::clamp(std::exp(mu_delta + sigma_delta * rng.next_normal()), 0.15, 4.0);
                    chunk.push_back(M1Event{t, MOTIF_CH[mid][0], MOTIF_VAL[mid][0], next_seq++, 0, uint8_t(mid)});
                    if (t + d1 < t_end && t + d1 < t_horizon) {
                        chunk.push_back(M1Event{t + d1, MOTIF_CH[mid][1], MOTIF_VAL[mid][1], next_seq++, 0, uint8_t(mid)});
                    }
                    if (t + d1 + d2 < t_end && t + d1 + d2 < t_horizon) {
                        chunk.push_back(M1Event{t + d1 + d2, MOTIF_CH[mid][2], MOTIF_VAL[mid][2], next_seq++, 0, uint8_t(mid)});
                    }
                }
            } else {
                // Background Poisson distractor
                int ch = static_cast<int>(rng.next_bounded(NUM_CHANNELS));
                double val = (rng.next_uniform() < 0.5) ? 0.6 : -0.6;
                chunk.push_back(M1Event{t, ch, val, next_seq++, 0, 255});
            }
        }
        gen_cursor_t = t_end;

        std::sort(chunk.begin(), chunk.end(), [](const M1Event& a, const M1Event& b) {
            if (a.t != b.t) return a.t < b.t;
            return a.seq < b.seq;
        });

        if (mode == InputMode::SHUFFLED_M1 && chunk.size() > 1) {
            // Preserve exact event times & count, permute (channel, value) across the chunk!
            for (size_t i = chunk.size() - 1; i > 0; --i) {
                size_t j = static_cast<size_t>(rng.next_bounded(static_cast<uint64_t>(i + 1)));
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
