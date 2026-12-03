#pragma once

#include "common.hpp"
#include "m1_stream.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

namespace exp0008 {

struct SeprsConfig {
    uint32_t N{1000};
    uint32_t D{16};
    uint32_t P_pools{16};
    uint32_t Q_max{2000000};
    double ei_frac{0.80};
    double d_min{0.2};
    double d_max{2.0};

    // Core biophysical & plasticity parameters (closed)
    double tau_a_base{2.0};
    double tau_f{4.0};
    double tau_z{3.0};
    double tau_cq{10.0};
    std::array<double, 3> tau_r{2.0, 16.0, 128.0};
    double theta_base{0.55};
    double alpha_f{0.45};
    double delta_f{0.45};
    double lambda_reset{0.15};
    double alpha_s{0.25};
    double eta_c{0.25};
    double eta_q{0.20};
    double eta_w{0.015};
    double gamma_decay{0.02};
    double eta_delta{0.05};
    double w_max{1.5};
    double W_fanin_max{4.0};

    // Modulation parameters (3D: [excite, tau, plast])
    double dt_mod{1.0};
    double tau_u{5.0};
    double eta_u{0.01};
    double lambda_u{0.005};
    std::array<double, 3> u_base{0.5, 0.5, 0.5};
    std::array<double, 3> M_err{0.8, -0.4, 0.8};

    // Variant / intervention flags
    bool freeze_plasticity{false};
    bool clamp_mod{false};
    bool sever_mod_feedback{false};
    bool scalar_mod{false};
    bool shuffle_mod{false};
    bool clamp_tau_mod{false};
    bool clamp_s_transport{false}; // PI #3: isolate w_eff=min(w,1) in s_eff diffusion while holding w_max fixed
    bool monitor_enabled{true};
    bool enable_cycle_detector{false}; // OFF by default per PI #1
    double t_horizon{5000.0};
    double t_novel{3000.0}; // independent of t_horizon (R2 prefix stability)
    double t_silence{-1.0}; // if >= 0, cease M1 arrivals after t_silence (seeded_silence arm)
    std::string variant_name{"default"};
};

struct SeprsEvent {
    double t_arr{0.0};
    uint8_t kind_rank{0}; // 0=EXT, 1=INT
    int32_t dst{0};
    int32_t src{-1}; // -1 for external
    uint64_t seq_id{0};
    uint32_t edge_idx{0};
    uint32_t gen_depth{0}; // 0=external, +1 per firing (causal ancestry depth)
    // Immutable payload snapshots (PDES race fix + exact 3-band r_snap)
    float z_re{0.0f};
    float z_im{0.0f};
    float r_snap[3]{0.0f, 0.0f, 0.0f};
    float s_snap{0.0f};
    double H_r_snap{0.0};
    float ext_val{0.0f};
};

inline bool seprs_event_less(const SeprsEvent& a, const SeprsEvent& b) noexcept {
    if (a.t_arr != b.t_arr) return a.t_arr < b.t_arr;
    if (a.kind_rank != b.kind_rank) return a.kind_rank < b.kind_rank;
    if (a.dst != b.dst) return a.dst < b.dst;
    if (a.src != b.src) return a.src < b.src;
    return a.seq_id < b.seq_id;
}

// Preallocated arena + index-based 2-ary binary min-heap (zero allocation hot loop)
struct SeprsEventQueue {
    std::vector<SeprsEvent> arena;
    std::vector<uint32_t> free_list;
    std::vector<uint32_t> heap;
    uint32_t max_cap{2000000};

    void init(uint32_t cap) {
        max_cap = cap;
        arena.clear();
        free_list.clear();
        heap.clear();
        arena.reserve(std::min<uint32_t>(cap, 262144));
        heap.reserve(std::min<uint32_t>(cap, 262144));
    }

    size_t size() const noexcept { return heap.size(); }
    bool empty() const noexcept { return heap.empty(); }

    const SeprsEvent& top() const noexcept { return arena[heap[0]]; }

    bool push(const SeprsEvent& ev) {
        if (heap.size() >= max_cap) return false;
        uint32_t idx;
        if (!free_list.empty()) {
            idx = free_list.back();
            free_list.pop_back();
            arena[idx] = ev;
        } else {
            idx = static_cast<uint32_t>(arena.size());
            arena.push_back(ev);
        }
        size_t pos = heap.size();
        heap.push_back(idx);
        sift_up(pos);
        return true;
    }

    SeprsEvent pop() {
        uint32_t top_idx = heap[0];
        SeprsEvent ev = arena[top_idx];
        free_list.push_back(top_idx);
        uint32_t last = heap.back();
        heap.pop_back();
        if (!heap.empty()) {
            heap[0] = last;
            sift_down(0);
        }
        return ev;
    }

    void sift_up(size_t pos) noexcept {
        while (pos > 0) {
            size_t parent = (pos - 1) >> 1;
            if (seprs_event_less(arena[heap[pos]], arena[heap[parent]])) {
                std::swap(heap[pos], heap[parent]);
                pos = parent;
            } else {
                break;
            }
        }
    }

    void sift_down(size_t pos) noexcept {
        const size_t n = heap.size();
        while (true) {
            size_t l = (pos << 1) + 1;
            size_t r = l + 1;
            size_t smallest = pos;
            if (l < n && seprs_event_less(arena[heap[l]], arena[heap[smallest]])) smallest = l;
            if (r < n && seprs_event_less(arena[heap[r]], arena[heap[smallest]])) smallest = r;
            if (smallest != pos) {
                std::swap(heap[pos], heap[smallest]);
                pos = smallest;
            } else {
                break;
            }
        }
    }

    // Export sorted events for canonical serialization/hashing
    std::vector<SeprsEvent> snapshot_sorted() const {
        std::vector<SeprsEvent> out;
        out.reserve(heap.size());
        for (uint32_t idx : heap) out.push_back(arena[idx]);
        std::sort(out.begin(), out.end(), seprs_event_less);
        return out;
    }
};

class SeprsEngine {
public:
    SeprsConfig cfg{};
    uint64_t root_seed{101};
    uint64_t cond_id{0};
    Xoshiro256SS rng{};
    M1Stream stream{};
    WorkCounters counters{};
    LineageRingBuffer lineage{};
    OnlineDetector detector{};
    StatusCode status{StatusCode::RUNNING};
    std::string stop_witness{};
    uint32_t proven_cycle_period{0};

    // Node SoA arrays
    std::vector<int8_t> sign;       // +1 or -1
    std::vector<uint8_t> pool_id;   // 0..P-1
    std::vector<double> a;
    std::vector<double> f;
    std::vector<double> r0, r1, r2;
    std::vector<double> z_re, z_im;
    std::vector<double> s_eff;
    std::vector<double> t_last;
    std::vector<double> H_a_last;
    std::vector<double> H_r_last;
    std::vector<double> Theta_last;
    std::vector<double> ex_fanin_sum;
    std::vector<uint32_t> node_exec_count;

    // Outgoing CSR edges
    std::vector<uint32_t> row_ptr;
    std::vector<uint32_t> col_idx;
    std::vector<double> delay;
    std::vector<double> w;
    std::vector<double> d_re, d_im;
    std::vector<double> c_tr;
    std::vector<double> q_re, q_im;
    std::vector<double> edge_t_last;

    // Sensory channel mapping (12 channels -> disjoint node groups)
    std::array<std::vector<uint32_t>, 12> channel_nodes{};

    // Integrating clocks & O(1) static pool accumulators
    double t_now{0.0};
    double H_a{0.0};
    double H_r{0.0};
    double Theta{0.0};
    double t_mod_last{0.0};
    double next_mod_tick{1.0};
    uint64_t next_seq_id{0};

    std::array<double, 3> u{0.5, 0.5, 0.5};
    std::array<std::array<double, 16>, 3> W_u{};
    std::array<double, 16> A_pool{};
    std::array<double, 16> H_a_pool_last{};
    std::array<uint32_t, 16> pool_size{};
    double sum_s{0.0};
    double prev_bar_s{0.0};

    SeprsEventQueue pq{};

    // Telemetry window accumulators (read-only)
    double win_dw_sq{0.0};
    uint64_t win_fires{0};
    uint64_t win_impulses{0};
    uint64_t next_tel_exec{5000};
    double last_t_tel{0.0};
    uint32_t max_gen_depth{0};
    uint64_t post_silence_exec{0};
    uint32_t post_silence_max_gen_depth{0};
    std::array<double, 3> u_min{1.0, 1.0, 1.0};
    std::array<double, 3> u_max{0.0, 0.0, 0.0};
    std::array<double, 3> u_sum{0.0, 0.0, 0.0};
    uint64_t u_samples{0};
    uint64_t transition_ckpt_lag_exec{0};

    // Optional exact cycle detector ring (OFF by default)
    struct CycleSnap {
        uint64_t hash{0};
        uint64_t step{0};
        std::vector<uint8_t> bytes;
    };
    std::vector<CycleSnap> cycle_ring;
    uint64_t cycle_step{0};

    // Closed modulation functions
    inline double tau_a_of(const std::array<double, 3>& uv) const noexcept {
        double ut = cfg.clamp_tau_mod ? cfg.u_base[1] : uv[1];
        return cfg.tau_a_base * std::exp(0.7 * (ut - 0.5));
    }
    inline double gamma_tau_of(const std::array<double, 3>& uv) const noexcept {
        double ut = cfg.clamp_tau_mod ? cfg.u_base[1] : uv[1];
        return std::exp(0.7 * (ut - 0.5));
    }
    inline double omega_of(const std::array<double, 3>& uv) const noexcept {
        return 0.5 * (0.5 + uv[0]);
    }
    inline double gain_of(int8_t sg, const std::array<double, 3>& uv) const noexcept {
        return (sg > 0) ? (0.6 + 0.8 * uv[0]) : (1.2 - 0.4 * uv[0]);
    }

    static inline double sigmoid(double x) noexcept {
        return 1.0 / (1.0 + std::exp(-x));
    }

    static inline void norm0(double& x, double& y) noexcept {
        double n2 = x * x + y * y;
        if (n2 <= 1e-24) {
            x = 0.0;
            y = 0.0;
        } else {
            double inv = 1.0 / std::sqrt(n2);
            x *= inv;
            y *= inv;
        }
    }

    static inline void clip_norm1(double& x, double& y) noexcept {
        double n2 = x * x + y * y;
        if (n2 > 1.0) {
            double inv = 1.0 / std::sqrt(n2);
            x *= inv;
            y *= inv;
        }
    }

    void init(const SeprsConfig& c, uint64_t seed, uint64_t cid, InputMode imode) {
        double t0 = monotonic_now_sec();
        cfg = c;
        root_seed = seed;
        cond_id = cid;
        // R2 paired initialization: topology & initial weights depend ONLY on (root_seed, 0), NOT cond_id!
        rng.seed(derive_seed(seed, 0ULL, 0x53455052ULL));
        stream.init(imode, seed, 0ULL, cfg.t_horizon, cfg.t_novel, cfg.t_silence);
        counters = WorkCounters{};
        lineage = LineageRingBuffer{};
        detector = OnlineDetector{};
        status = StatusCode::RUNNING;
        stop_witness.clear();
        proven_cycle_period = 0;
        max_gen_depth = 0;
        post_silence_exec = 0;
        post_silence_max_gen_depth = 0;
        u_min = {1.0, 1.0, 1.0};
        u_max = {0.0, 0.0, 0.0};
        u_sum = {0.0, 0.0, 0.0};
        u_samples = 0;
        transition_ckpt_lag_exec = 0;
        cycle_ring.clear();
        cycle_step = 0;

        const uint32_t N = cfg.N;
        const uint32_t D = std::min(cfg.D, N > 1 ? N - 1 : 0);
        const uint32_t P = std::min<uint32_t>(cfg.P_pools, 16);
        cfg.P_pools = P;

        sign.assign(N, 1);
        pool_id.assign(N, 0);
        pool_size.fill(0);
        for (uint32_t i = 0; i < N; ++i) {
            sign[i] = (rng.next_uniform() < cfg.ei_frac) ? int8_t(1) : int8_t(-1);
            uint8_t p = static_cast<uint8_t>(i % P);
            pool_id[i] = p;
            pool_size[p]++;
        }

        a.assign(N, 0.0);
        f.assign(N, 0.0);
        r0.assign(N, 0.0);
        r1.assign(N, 0.0);
        r2.assign(N, 0.0);
        z_re.assign(N, 0.0);
        z_im.assign(N, 0.0);
        s_eff.assign(N, 0.0);
        t_last.assign(N, 0.0);
        H_a_last.assign(N, 0.0);
        H_r_last.assign(N, 0.0);
        Theta_last.assign(N, 0.0);
        ex_fanin_sum.assign(N, 0.0);
        node_exec_count.assign(N, 0);

        // Build sparse directed CSR graph
        row_ptr.assign(N + 1, 0);
        const size_t M = size_t(N) * D;
        col_idx.resize(M);
        delay.resize(M);
        w.resize(M);
        d_re.assign(M, 1.0);
        d_im.assign(M, 0.0);
        c_tr.assign(M, 0.0);
        q_re.assign(M, 0.0);
        q_im.assign(M, 0.0);
        edge_t_last.assign(M, 0.0);

        std::vector<uint32_t> chosen;
        chosen.reserve(D);
        for (uint32_t i = 0; i < N; ++i) {
            row_ptr[i] = i * D;
            chosen.clear();
            while (chosen.size() < D) {
                uint32_t j = static_cast<uint32_t>(rng.next_bounded(N));
                if (j == i) continue;
                bool dup = false;
                for (uint32_t x : chosen) if (x == j) { dup = true; break; }
                if (!dup) chosen.push_back(j);
            }
            std::sort(chosen.begin(), chosen.end());
            for (uint32_t k = 0; k < D; ++k) {
                size_t e = size_t(i) * D + k;
                uint32_t j = chosen[k];
                col_idx[e] = j;
                delay[e] = cfg.d_min + (cfg.d_max - cfg.d_min) * rng.next_uniform();
                double wij = 0.15 + 0.20 * rng.next_uniform();
                if (sign[i] > 0) {
                    if (ex_fanin_sum[j] + wij > cfg.W_fanin_max) {
                        wij = std::max(0.0, cfg.W_fanin_max - ex_fanin_sum[j]);
                    }
                    ex_fanin_sum[j] += wij;
                }
                w[e] = wij;
            }
        }
        row_ptr[N] = static_cast<uint32_t>(M);

        // Disjoint sensory channel mapping
        uint32_t per_ch = std::max<uint32_t>(1, std::min<uint32_t>(16, N / 24));
        for (int c_idx = 0; c_idx < 12; ++c_idx) {
            channel_nodes[c_idx].clear();
            for (uint32_t k = 0; k < per_ch; ++k) {
                uint32_t nid = (uint32_t(c_idx) * per_ch + k) % N;
                channel_nodes[c_idx].push_back(nid);
            }
        }

        t_now = 0.0;
        H_a = 0.0;
        H_r = 0.0;
        Theta = 0.0;
        t_mod_last = 0.0;
        next_mod_tick = cfg.dt_mod;
        next_seq_id = 0;
        u = cfg.u_base;
        for (auto& row : W_u) row.fill(0.0);
        A_pool.fill(0.0);
        H_a_pool_last.fill(0.0);
        sum_s = 0.0;
        prev_bar_s = 0.0;

        pq.init(cfg.Q_max);
        win_dw_sq = 0.0;
        win_fires = 0;
        win_impulses = 0;
        next_tel_exec = 5000;
        last_t_tel = 0.0;
        counters.t_init_sec = monotonic_now_sec() - t0;
    }

    inline void advance_clocks_to(double t) noexcept {
        if (t <= t_mod_last) return;
        double dt = t - t_mod_last;
        H_a += dt / tau_a_of(u);
        H_r += dt / gamma_tau_of(u);
        Theta += omega_of(u) * dt;
        t_mod_last = t;
    }

    // Exact lazy decay of unit j to current clocks (at time t_now)
    inline void decay_unit(uint32_t j, double t) noexcept {
        double dt = t - t_last[j];
        if (dt > 0.0) {
            double dHa = H_a - H_a_last[j];
            double dHr = H_r - H_r_last[j];
            double dTh = Theta - Theta_last[j];
            a[j] *= std::exp(-dHa);
            f[j] *= std::exp(-dt / cfg.tau_f);
            r0[j] *= std::exp(-dHr / cfg.tau_r[0]);
            r1[j] *= std::exp(-dHr / cfg.tau_r[1]);
            r2[j] *= std::exp(-dHr / cfg.tau_r[2]);
            double ez = std::exp(-dt / cfg.tau_z);
            double cs = std::cos(dTh);
            double sn = std::sin(dTh);
            double zr = z_re[j];
            double zi = z_im[j];
            z_re[j] = (cs * zr - sn * zi) * ez;
            z_im[j] = (sn * zr + cs * zi) * ez;
        }
        // Always update clock stamps AFTER decay (PI #2)
        t_last[j] = t;
        H_a_last[j] = H_a;
        H_r_last[j] = H_r;
        Theta_last[j] = Theta;
    }

    inline void update_pool_acc(uint32_t j, double a_decayed, double a_new) noexcept {
        uint8_t p = pool_id[j];
        double dHa = H_a - H_a_pool_last[p];
        if (dHa > 0.0) {
            A_pool[p] *= std::exp(-dHa);
            H_a_pool_last[p] = H_a;
        }
        A_pool[p] += (a_new - a_decayed) / double(pool_size[p]);
        if (A_pool[p] < 0.0 && A_pool[p] > -1e-12) A_pool[p] = 0.0;
    }

    // Exact O(1) modulation tick at time t
    void do_mod_tick(double t) noexcept {
        advance_clocks_to(t);
        t_now = t;
        counters.n_ticks++;
        // Decay all P <= 16 pools to current H_a
        for (uint32_t p = 0; p < cfg.P_pools; ++p) {
            double dHa = H_a - H_a_pool_last[p];
            if (dHa > 0.0) {
                A_pool[p] *= std::exp(-dHa);
                H_a_pool_last[p] = H_a;
            }
        }
        double bar_s = sum_s / double(cfg.N);

        if (!cfg.clamp_mod) {
            std::array<double, 3> u_next = u;
            for (int k = 0; k < 3; ++k) {
                double drive = cfg.M_err[k] * bar_s;
                if (!cfg.sever_mod_feedback) {
                    for (uint32_t p = 0; p < cfg.P_pools; ++p) {
                        drive += W_u[k][p] * A_pool[p];
                    }
                }
                double du = (cfg.dt_mod / cfg.tau_u) * (-(u[k] - cfg.u_base[k]) + (sigmoid(drive) - 0.5));
                u_next[k] = std::clamp(u[k] + du, 0.0, 1.0);
            }
            if (cfg.scalar_mod) {
                double mean_u = (u_next[0] + u_next[1] + u_next[2]) / 3.0;
                u_next = {mean_u, mean_u, mean_u};
            } else if (cfg.shuffle_mod) {
                // Deterministic cyclic permutation of modulation channels for I2_shuffle_mod
                std::swap(u_next[0], u_next[1]);
                std::swap(u_next[1], u_next[2]);
            }
            u = u_next;

            if (!cfg.freeze_plasticity && !cfg.sever_mod_feedback) {
                double ds = bar_s - prev_bar_s;
                for (int k = 0; k < 3; ++k) {
                    for (uint32_t p = 0; p < cfg.P_pools; ++p) {
                        double nw = W_u[k][p] + cfg.eta_u * ds * A_pool[p] - cfg.lambda_u * W_u[k][p];
                        W_u[k][p] = std::clamp(nw, -1.0, 1.0);
                    }
                }
            }
        }
        prev_bar_s = bar_s;
        for (int k = 0; k < 3; ++k) {
            if (u[k] < u_min[k]) u_min[k] = u[k];
            if (u[k] > u_max[k]) u_max[k] = u[k];
            u_sum[k] += u[k];
        }
        u_samples++;
        next_mod_tick += cfg.dt_mod;
    }

    // Fire unit j if above threshold
    void maybe_fire(uint32_t j, double t, uint32_t incoming_depth) {
        double thresh = cfg.theta_base + cfg.alpha_f * f[j];
        if (a[j] < thresh) return;

        double a_before = a[j];
        f[j] = std::clamp(f[j] + cfg.delta_f, 0.0, 1.0);
        r0[j] = std::clamp(r0[j] + (1.0 - r0[j]) * a_before, 0.0, 1.0);
        r1[j] = std::clamp(r1[j] + (1.0 - r1[j]) * a_before, 0.0, 1.0);
        r2[j] = std::clamp(r2[j] + (1.0 - r2[j]) * a_before, 0.0, 1.0);
        double a_after = cfg.lambda_reset * a_before;
        update_pool_acc(j, a_before, a_after);
        a[j] = a_after;

        double zrn = z_re[j], zin = z_im[j];
        norm0(zrn, zin);

        uint32_t next_depth = incoming_depth + 1;
        if (next_depth > max_gen_depth) max_gen_depth = next_depth;

        win_fires++;
        uint32_t beg = row_ptr[j];
        uint32_t end = row_ptr[j + 1];
        for (uint32_t e = beg; e < end; ++e) {
            counters.n_attempted++;
            SeprsEvent ev;
            ev.t_arr = t + delay[e];
            ev.kind_rank = 1;
            ev.dst = static_cast<int32_t>(col_idx[e]);
            ev.src = static_cast<int32_t>(j);
            ev.seq_id = next_seq_id++;
            ev.edge_idx = e;
            ev.gen_depth = next_depth;
            ev.z_re = static_cast<float>(zrn);
            ev.z_im = static_cast<float>(zin);
            ev.r_snap[0] = static_cast<float>(r0[j]);
            ev.r_snap[1] = static_cast<float>(r1[j]);
            ev.r_snap[2] = static_cast<float>(r2[j]);
            ev.s_snap = static_cast<float>(s_eff[j]);
            ev.H_r_snap = H_r;
            if (!pq.push(ev)) {
                counters.dropped_events++;
                status = StatusCode::RESOURCE_LIMIT;
                stop_witness = "SEPRS-core PQ overflow (> Q_max=" + std::to_string(cfg.Q_max) + ")";
                return;
            }
        }
    }

    // Deliver one event (internal or external)
    void deliver_event(const SeprsEvent& ev) {
        if (ev.t_arr < t_now - 1e-12) {
            status = StatusCode::INVALID_NUMERIC;
            stop_witness = "Backward-time event in SEPRS-core";
            return;
        }
        advance_clocks_to(ev.t_arr);
        t_now = ev.t_arr;

        const uint32_t j = static_cast<uint32_t>(ev.dst);
        decay_unit(j, t_now);
        const double a_pre = a[j];

        if (ev.src < 0) {
            // External event (src = -1)
            double I_ext = 0.4 + 0.4 * std::abs(double(ev.ext_val));
            double a_new = std::clamp(a_pre + I_ext, 0.0, 1.0);
            update_pool_acc(j, a_pre, a_new);
            a[j] = a_new;

            double ang = 3.14159265358979323846 * double(ev.ext_val);
            z_re[j] += I_ext * std::cos(ang);
            z_im[j] += I_ext * std::sin(ang);
            clip_norm1(z_re[j], z_im[j]);

            double s_old = s_eff[j];
            double s_new = std::clamp(I_ext - a_pre, -1.0, 1.0);
            s_eff[j] = s_new;
            sum_s += (s_new - s_old);
        } else {
            // Internal event (src = i >= 0) with exact 3-band r_snap
            const uint32_t e = ev.edge_idx;
            const uint32_t i = static_cast<uint32_t>(ev.src);
            double dHr = H_r - ev.H_r_snap;
            double ra0 = double(ev.r_snap[0]) * std::exp(-dHr / cfg.tau_r[0]);
            double ra1 = double(ev.r_snap[1]) * std::exp(-dHr / cfg.tau_r[1]);
            double ra2 = double(ev.r_snap[2]) * std::exp(-dHr / cfg.tau_r[2]);
            double r_arr = std::max({ra0, ra1, ra2});

            double edt = t_now - edge_t_last[e];
            if (edt > 0.0) {
                double ec = std::exp(-edt / cfg.tau_cq);
                c_tr[e] *= ec;
                q_re[e] *= ec;
                q_im[e] *= ec;
                edge_t_last[e] = t_now;
            }

            // Phase coherence chi_ij with safe norm0 (0.5 if either phasor is zero)
            double zjr = z_re[j], zji = z_im[j];
            norm0(zjr, zji);
            double zir = double(ev.z_re), zii = double(ev.z_im);
            double chi = 0.5;
            if ((zjr != 0.0 || zji != 0.0) && (zir != 0.0 || zii != 0.0)) {
                // Rotate z_i by d_ij = (d_re, d_im)
                double rot_r = d_re[e] * zir - d_im[e] * zii;
                double rot_i = d_im[e] * zir + d_re[e] * zii;
                chi = 0.5 * (1.0 + (zjr * rot_r + zji * rot_i));
            }

            double da = double(sign[i]) * gain_of(sign[i], u) * w[e] * chi * (1.0 - f[j]);
            double a_new = std::clamp(a_pre + da, 0.0, 1.0);
            update_pool_acc(j, a_pre, a_new);
            a[j] = a_new;

            double rot_r = d_re[e] * zir - d_im[e] * zii;
            double rot_i = d_im[e] * zir + d_re[e] * zii;
            z_re[j] += std::abs(da) * rot_r;
            z_im[j] += std::abs(da) * rot_i;
            clip_norm1(z_re[j], z_im[j]);

            // Diffuse local mismatch (strictly 0 if no prior external event occurred)
            double s_old = s_eff[j];
            double w_s_eff = cfg.clamp_s_transport ? std::min(w[e], 1.0) : w[e];
            double s_new = std::clamp((1.0 - cfg.alpha_s) * s_old + cfg.alpha_s * w_s_eff * double(ev.s_snap), -1.0, 1.0);
            s_eff[j] = s_new;
            sum_s += (s_new - s_old);

            // Traces & weights
            c_tr[e] = std::clamp(c_tr[e] + cfg.eta_c * r_arr * a_new, 0.0, 1.0);
            // Relative phase rotation R(-atan2(z_i)) * z_j == conj(z_i) * z_j (when z_i unit)
            double rel_r = zir * z_re[j] + zii * z_im[j];
            double rel_i = -zii * z_re[j] + zir * z_im[j];
            q_re[e] = (1.0 - cfg.eta_q) * q_re[e] + cfg.eta_q * std::abs(da) * rel_r;
            q_im[e] = (1.0 - cfg.eta_q) * q_im[e] + cfg.eta_q * std::abs(da) * rel_i;
            clip_norm1(q_re[e], q_im[e]);

            if (!cfg.freeze_plasticity) {
                double w_old = w[e];
                double dw = cfg.eta_w * u[2] * (s_new * c_tr[e] - cfg.gamma_decay * w_old);
                double w_cand = std::clamp(w_old + dw, 0.0, cfg.w_max);
                if (sign[i] > 0) {
                    double delta = w_cand - w_old;
                    if (delta > 0.0 && ex_fanin_sum[j] + delta > cfg.W_fanin_max) {
                        delta = std::max(0.0, cfg.W_fanin_max - ex_fanin_sum[j]);
                        w_cand = w_old + delta;
                    }
                    ex_fanin_sum[j] += (w_cand - w_old);
                }
                w[e] = w_cand;
                double actual_dw = w_cand - w_old;
                if (actual_dw != 0.0) {
                    counters.n_plasticity_updates++;
                    win_dw_sq += actual_dw * actual_dw;
                    if (std::abs(actual_dw) > 0.005) {
                        uint32_t ph = fnv1a_32(reinterpret_cast<const uint8_t*>(&i), sizeof(i));
                        uint32_t ch = fnv1a_32(reinterpret_cast<const uint8_t*>(&e), sizeof(e));
                        lineage.record(ph, ch, j, 0, t_now);
                    }
                }
                double nd_r = d_re[e] + cfg.eta_delta * u[2] * c_tr[e] * (q_re[e] - d_re[e]);
                double nd_i = d_im[e] + cfg.eta_delta * u[2] * c_tr[e] * (q_im[e] - d_im[e]);
                norm0(nd_r, nd_i);
                if (nd_r != 0.0 || nd_i != 0.0) {
                    d_re[e] = nd_r;
                    d_im[e] = nd_i;
                }
            }
        }

        if (!std::isfinite(a[j]) || !std::isfinite(s_eff[j])) {
            status = StatusCode::INVALID_NUMERIC;
            stop_witness = "NaN/Inf detected in SEPRS-core unit state";
            return;
        }

        counters.n_executed++;
        counters.t_sim = t_now;
        if (cfg.t_silence >= 0.0 && t_now > cfg.t_silence) {
            post_silence_exec++;
            if (ev.gen_depth > post_silence_max_gen_depth) post_silence_max_gen_depth = ev.gen_depth;
        }
        node_exec_count[j]++;
        win_impulses++;

        maybe_fire(j, t_now, ev.gen_depth);
    }

    double compute_wu_fro() const noexcept {
        double s = 0.0;
        for (int k = 0; k < 3; ++k) {
            for (uint32_t p = 0; p < cfg.P_pools; ++p) s += W_u[k][p] * W_u[k][p];
        }
        return std::sqrt(s);
    }

    void compute_w_stats(double& mean_w, double& std_w, double& sat_frac) const noexcept {
        if (w.empty()) { mean_w = std_w = sat_frac = 0.0; return; }
        double s1 = 0.0, s2 = 0.0;
        size_t sat = 0;
        double thr = 0.99 * cfg.w_max;
        for (double x : w) {
            s1 += x;
            s2 += x * x;
            if (x >= thr) sat++;
        }
        double inv = 1.0 / double(w.size());
        mean_w = s1 * inv;
        std_w = std::sqrt(std::max(0.0, s2 * inv - mean_w * mean_w));
        sat_frac = double(sat) * inv;
    }

    // Exact conservative ABSORBING_EXTINCTION check (PI #1 compliant: full developmental invariance)
    bool check_absorbing_extinction() noexcept {
        if (!cfg.monitor_enabled) return false;
        if (!pq.empty()) return false;
        if (stream.has_future_events_after(t_now)) return false;

        // Check exact zero across all unit states (a, f, r, z, s_eff)
        for (uint32_t j = 0; j < cfg.N; ++j) {
            if (a[j] != 0.0 || f[j] != 0.0 || r0[j] != 0.0 || r1[j] != 0.0 || r2[j] != 0.0 ||
                z_re[j] != 0.0 || z_im[j] != 0.0 || s_eff[j] != 0.0) {
                return false;
            }
        }
        // Check modulation & W_u are strictly stationary at equilibrium
        if (!cfg.clamp_mod) {
            for (int k = 0; k < 3; ++k) {
                if (std::abs(u[k] - cfg.u_base[k]) != 0.0) return false;
                for (uint32_t p = 0; p < cfg.P_pools; ++p) {
                    if (W_u[k][p] != 0.0) return false;
                }
            }
        }
        return true;
    }

    // Build canonical state byte vector for optional bit-exact PROVEN_CYCLE check (autonomous deterministic only)
    std::vector<uint8_t> canonical_state_bytes() const {
        BinaryWriter wtr;
        wtr.vec(a);
        wtr.vec(f);
        wtr.vec(r0);
        wtr.vec(r1);
        wtr.vec(r2);
        wtr.vec(z_re);
        wtr.vec(z_im);
        wtr.vec(s_eff);
        wtr.vec(w);
        wtr.vec(d_re);
        wtr.vec(d_im);
        wtr.vec(c_tr);
        wtr.vec(q_re);
        wtr.vec(q_im);
        wtr.pod(u);
        wtr.pod(W_u);
        wtr.pod(A_pool);
        wtr.pod(sum_s);
        wtr.pod(prev_bar_s);
        double mod_phase = next_mod_tick - t_now;
        wtr.pod(mod_phase);
        auto evs = pq.snapshot_sorted();
        uint64_t qsz = evs.size();
        wtr.pod(qsz);
        for (const auto& ev : evs) {
            double rel_t = ev.t_arr - t_now;
            wtr.pod(rel_t);
            wtr.pod(ev.kind_rank);
            wtr.pod(ev.dst);
            wtr.pod(ev.src);
            wtr.pod(ev.edge_idx);
            wtr.pod(ev.z_re);
            wtr.pod(ev.z_im);
            wtr.pod(ev.r_snap);
            wtr.pod(ev.s_snap);
        }
        return wtr.buf;
    }

    // Read-only telemetry frame computation (zero state mutation!)
    void record_telemetry_if_due() {
        if (!cfg.monitor_enabled) return;
        if (counters.n_executed < next_tel_exec) return;
        next_tel_exec = counters.n_executed + 5000;

        TelemetryFrame tf;
        tf.n_executed = counters.n_executed;
        tf.t_sim = t_now;
        double sum_a = 0.0;
        std::array<double, 8> occ{};
        occ.fill(0.0);
        for (uint32_t j = 0; j < cfg.N; ++j) {
            double dHa = H_a - H_a_last[j];
            double aj = a[j] * std::exp(-dHa);
            sum_a += aj;
            int bin = std::min(7, static_cast<int>(aj * 8.0));
            occ[bin] += 1.0;
        }
        for (double& x : occ) x /= double(cfg.N);
        tf.mean_activity = sum_a / double(cfg.N);
        double ent = 0.0;
        for (double p : occ) if (p > 1e-12) ent -= p * std::log(p);
        tf.active_entropy = ent;
        tf.slow_drift_rate = std::sqrt(win_dw_sq) / std::max(1.0, double(cfg.N));
        tf.mod_norm = std::sqrt((u[0] - 0.5) * (u[0] - 0.5) + (u[1] - 0.5) * (u[1] - 0.5) + (u[2] - 0.5) * (u[2] - 0.5));
        lineage.summarize(tf.lineage_unique_ratio, tf.monoculture_top1);
        tf.branching_ratio = (win_impulses > 0) ? (double(win_fires * cfg.D) / double(win_impulses)) : 0.0;

        std::vector<double> exec_f(cfg.N);
        for (uint32_t j = 0; j < cfg.N; ++j) exec_f[j] = double(node_exec_count[j]);
        tf.compute_gini = compute_gini(exec_f);

        detector.update(tf, occ);
        win_dw_sq = 0.0;
        win_fires = 0;
        win_impulses = 0;
        last_t_tel = t_now;
    }

    // Run until E_target, wall_deadline, or circuit-breaker termination
    void run(uint64_t E_target, double wall_deadline_sec) {
        double t_start = monotonic_now_sec();
        uint64_t loop_iter = 0;

        while (status == StatusCode::RUNNING && counters.n_executed < E_target) {
            if ((++loop_iter & 1023u) == 0u) {
                if (g_exp0008_stop_flag || monotonic_now_sec() >= wall_deadline_sec) {
                    status = StatusCode::ADMINISTRATIVE_CENSOR;
                    stop_witness = g_exp0008_stop_flag ? "SIGTERM received; clean checkpoint saved" : "Wall deadline reached";
                    break;
                }
            }

            // Determine next event time among: PQ top, next external M1 event, next mod tick
            M1Event next_ext;
            bool has_ext = stream.peek_next(next_ext);
            bool has_pq = !pq.empty();

            if (!has_pq && !has_ext) {
                if (check_absorbing_extinction()) {
                    status = StatusCode::ABSORBING_EXTINCTION;
                    stop_witness = "SEPRS-core certified full-state absorbing extinction (Q empty, no future M1, all unit/mod states invariant)";
                    break;
                }
                if (t_now >= cfg.t_horizon) {
                    status = StatusCode::COMPLETED_BUDGET;
                    stop_witness = "Reached t_horizon";
                    break;
                }
                // Advance to next mod tick cleanly (QUIESCENT_WAIT)
                double target = std::min(next_mod_tick, cfg.t_horizon);
                counters.quiescent_jumps++;
                do_mod_tick(target);
                continue;
            }

            double t_pq = has_pq ? pq.top().t_arr : std::numeric_limits<double>::infinity();
            double t_ext = has_ext ? next_ext.t : std::numeric_limits<double>::infinity();
            double t_next = std::min({t_pq, t_ext, next_mod_tick});

            // Hard t_horizon boundary (R2: enforce consistent matched exposure even if PQ active!)
            if (t_next > cfg.t_horizon) {
                advance_clocks_to(cfg.t_horizon);
                t_now = cfg.t_horizon;
                counters.t_sim = t_now;
                status = StatusCode::COMPLETED_BUDGET;
                stop_witness = "Reached t_horizon";
                break;
            }

            if (next_mod_tick <= t_pq && next_mod_tick <= t_ext) {
                if (!has_pq) counters.quiescent_jumps++;
                do_mod_tick(next_mod_tick);
            } else if (has_ext && t_ext <= t_pq) {
                stream.pop_next(next_ext);
                counters.n_ticks++;
                // Enqueue external impulses for mapped sensory nodes
                const auto& nodes = channel_nodes[next_ext.channel % 12];
                for (uint32_t nid : nodes) {
                    SeprsEvent ev;
                    ev.t_arr = next_ext.t;
                    ev.kind_rank = 0;
                    ev.dst = static_cast<int32_t>(nid);
                    ev.src = -1;
                    ev.seq_id = next_seq_id++;
                    ev.gen_depth = 0;
                    ev.ext_val = static_cast<float>(next_ext.value);
                    if (!pq.push(ev)) {
                        counters.dropped_events++;
                        status = StatusCode::RESOURCE_LIMIT;
                        stop_witness = "SEPRS-core PQ overflow on external event";
                        break;
                    }
                }
            } else {
                SeprsEvent ev = pq.pop();
                deliver_event(ev);
                if (status != StatusCode::RUNNING) break;
                record_telemetry_if_due();

                // Optional exact cycle detection (autonomous deterministic only, OFF by default)
                if (cfg.monitor_enabled && cfg.enable_cycle_detector && !stream.has_future_events_after(t_now)) {
                    // Decay all units to t_now ONLY when cycle detector is explicitly enabled on tiny autonomous fixture
                    for (uint32_t j = 0; j < cfg.N; ++j) decay_unit(j, t_now);
                    auto bytes = canonical_state_bytes();
                    uint64_t h = fnv1a_64(bytes.data(), bytes.size());
                    cycle_step++;
                    for (const auto& prev : cycle_ring) {
                        if (prev.hash == h && prev.bytes.size() == bytes.size() &&
                            std::memcmp(prev.bytes.data(), bytes.data(), bytes.size()) == 0) {
                            proven_cycle_period = static_cast<uint32_t>(cycle_step - prev.step);
                            status = (proven_cycle_period == 1) ? StatusCode::PROVEN_FIXED_POINT : StatusCode::PROVEN_CYCLE;
                            stop_witness = "Bit-exact memcmp==0 full canonical state recurrence, period=" + std::to_string(proven_cycle_period);
                            break;
                        }
                    }
                    if (cycle_ring.size() < 64) {
                        cycle_ring.push_back(CycleSnap{h, cycle_step, std::move(bytes)});
                    }
                }
            }
        }

        if (status == StatusCode::RUNNING && counters.n_executed >= E_target) {
            status = StatusCode::COMPLETED_BUDGET;
            stop_witness = "Reached E_target";
        }
        counters.t_sim_pure_sec += monotonic_now_sec() - t_start;
    }

    // Bit-exact state digest (for monitor-disabled parity & OS restart parity)
    std::string state_digest() const {
        SHA256 h;
        h.update_pod(t_now);
        h.update_pod(H_a);
        h.update_pod(H_r);
        h.update_pod(Theta);
        h.update_pod(t_mod_last);
        h.update_pod(next_mod_tick);
        h.update_pod(next_seq_id);
        h.update_pod(u);
        h.update_pod(W_u);
        h.update_pod(A_pool);
        h.update_pod(H_a_pool_last);
        h.update_pod(sum_s);
        h.update_pod(prev_bar_s);
        h.update_pod(rng.s);
        h.update(a.data(), a.size() * sizeof(double));
        h.update(f.data(), f.size() * sizeof(double));
        h.update(r0.data(), r0.size() * sizeof(double));
        h.update(r1.data(), r1.size() * sizeof(double));
        h.update(r2.data(), r2.size() * sizeof(double));
        h.update(z_re.data(), z_re.size() * sizeof(double));
        h.update(z_im.data(), z_im.size() * sizeof(double));
        h.update(s_eff.data(), s_eff.size() * sizeof(double));
        h.update(t_last.data(), t_last.size() * sizeof(double));
        h.update(H_a_last.data(), H_a_last.size() * sizeof(double));
        h.update(H_r_last.data(), H_r_last.size() * sizeof(double));
        h.update(Theta_last.data(), Theta_last.size() * sizeof(double));
        h.update(w.data(), w.size() * sizeof(double));
        h.update(d_re.data(), d_re.size() * sizeof(double));
        h.update(d_im.data(), d_im.size() * sizeof(double));
        h.update(c_tr.data(), c_tr.size() * sizeof(double));
        h.update(q_re.data(), q_re.size() * sizeof(double));
        h.update(q_im.data(), q_im.size() * sizeof(double));
        auto evs = pq.snapshot_sorted();
        uint64_t qsz = evs.size();
        h.update_pod(qsz);
        for (const auto& ev : evs) {
            h.update_pod(ev.t_arr); h.update_pod(ev.kind_rank); h.update_pod(ev.dst);
            h.update_pod(ev.src); h.update_pod(ev.seq_id); h.update_pod(ev.edge_idx);
            h.update_pod(ev.gen_depth); h.update_pod(ev.z_re); h.update_pod(ev.z_im);
            h.update_pod(ev.r_snap); h.update_pod(ev.s_snap); h.update_pod(ev.H_r_snap);
            h.update_pod(ev.ext_val);
        }
        stream.hash_state(h);
        return h.hex_digest();
    }

    // Full digest INCLUDING measurement/telemetry state (for OS restart parity including detector & lineage!)
    std::string full_digest_with_telemetry() const {
        SHA256 h;
        std::string sd = state_digest();
        h.update(sd.data(), sd.size());
        lineage.hash_state(h);
        detector.hash_state(h);
        h.update_pod(counters.n_executed);
        h.update_pod(counters.n_ticks);
        h.update_pod(counters.n_attempted);
        h.update_pod(counters.n_plasticity_updates);
        h.update_pod(max_gen_depth);
        return h.hex_digest();
    }

    // Full atomic checkpoint serialization
    std::vector<uint8_t> serialize_checkpoint(const std::string& config_hash, const std::string& git_sha) const {
        BinaryWriter wtr;
        wtr.str("SEPRS_CORE");
        wtr.str(config_hash);
        wtr.str(git_sha);
        wtr.pod(cfg.N); wtr.pod(cfg.D); wtr.pod(cfg.P_pools); wtr.pod(cfg.Q_max);
        wtr.pod(cfg.ei_frac); wtr.pod(cfg.d_min); wtr.pod(cfg.d_max);
        wtr.pod(cfg.tau_a_base); wtr.pod(cfg.tau_f); wtr.pod(cfg.tau_z); wtr.pod(cfg.tau_cq);
        wtr.pod(cfg.tau_r); wtr.pod(cfg.theta_base); wtr.pod(cfg.alpha_f); wtr.pod(cfg.delta_f);
        wtr.pod(cfg.lambda_reset); wtr.pod(cfg.alpha_s); wtr.pod(cfg.eta_c); wtr.pod(cfg.eta_q);
        wtr.pod(cfg.eta_w); wtr.pod(cfg.gamma_decay); wtr.pod(cfg.eta_delta); wtr.pod(cfg.w_max);
        wtr.pod(cfg.W_fanin_max); wtr.pod(cfg.dt_mod); wtr.pod(cfg.tau_u); wtr.pod(cfg.eta_u);
        wtr.pod(cfg.lambda_u); wtr.pod(cfg.u_base); wtr.pod(cfg.M_err);
        wtr.pod(cfg.freeze_plasticity); wtr.pod(cfg.clamp_mod); wtr.pod(cfg.sever_mod_feedback);
        wtr.pod(cfg.scalar_mod); wtr.pod(cfg.shuffle_mod); wtr.pod(cfg.clamp_tau_mod);
        wtr.pod(cfg.clamp_s_transport);
        wtr.pod(cfg.monitor_enabled); wtr.pod(cfg.enable_cycle_detector); wtr.pod(cfg.t_horizon); wtr.pod(cfg.t_novel);
        wtr.pod(cfg.t_silence);
        wtr.str(cfg.variant_name);

        wtr.pod(root_seed); wtr.pod(cond_id); wtr.pod(rng.s);
        stream.serialize(wtr);
        wtr.pod(counters);
        lineage.serialize(wtr);
        detector.serialize(wtr);
        wtr.pod(status);
        wtr.str(stop_witness);
        wtr.pod(proven_cycle_period);
        wtr.pod(max_gen_depth);
        wtr.pod(post_silence_exec);
        wtr.pod(post_silence_max_gen_depth);
        wtr.pod(u_min); wtr.pod(u_max); wtr.pod(u_sum); wtr.pod(u_samples);

        wtr.vec(sign); wtr.vec(pool_id); wtr.vec(a); wtr.vec(f);
        wtr.vec(r0); wtr.vec(r1); wtr.vec(r2); wtr.vec(z_re); wtr.vec(z_im);
        wtr.vec(s_eff); wtr.vec(t_last); wtr.vec(H_a_last); wtr.vec(H_r_last); wtr.vec(Theta_last);
        wtr.vec(ex_fanin_sum); wtr.vec(node_exec_count);
        wtr.vec(row_ptr); wtr.vec(col_idx); wtr.vec(delay); wtr.vec(w);
        wtr.vec(d_re); wtr.vec(d_im); wtr.vec(c_tr); wtr.vec(q_re); wtr.vec(q_im); wtr.vec(edge_t_last);
        for (int c_idx = 0; c_idx < 12; ++c_idx) wtr.vec(channel_nodes[c_idx]);

        wtr.pod(t_now); wtr.pod(H_a); wtr.pod(H_r); wtr.pod(Theta);
        wtr.pod(t_mod_last); wtr.pod(next_mod_tick); wtr.pod(next_seq_id);
        wtr.pod(u); wtr.pod(W_u); wtr.pod(A_pool); wtr.pod(H_a_pool_last); wtr.pod(pool_size);
        wtr.pod(sum_s); wtr.pod(prev_bar_s);

        auto evs = pq.snapshot_sorted();
        wtr.vec(evs);
        wtr.pod(win_dw_sq); wtr.pod(win_fires); wtr.pod(win_impulses);
        wtr.pod(next_tel_exec); wtr.pod(last_t_tel);
        return wtr.buf;
    }

    void deserialize_checkpoint(const std::vector<uint8_t>& buf, std::string* out_cfg_hash = nullptr, std::string* out_git_sha = nullptr) {
        BinaryReader rdr{buf.data(), buf.size(), 0};
        std::string tag, chash, gsha;
        rdr.str(tag);
        if (tag != "SEPRS_CORE") throw std::runtime_error("Checkpoint substrate mismatch: " + tag);
        rdr.str(chash); rdr.str(gsha);
        if (out_cfg_hash) *out_cfg_hash = chash;
        if (out_git_sha) *out_git_sha = gsha;

        rdr.pod(cfg.N); rdr.pod(cfg.D); rdr.pod(cfg.P_pools); rdr.pod(cfg.Q_max);
        rdr.pod(cfg.ei_frac); rdr.pod(cfg.d_min); rdr.pod(cfg.d_max);
        rdr.pod(cfg.tau_a_base); rdr.pod(cfg.tau_f); rdr.pod(cfg.tau_z); rdr.pod(cfg.tau_cq);
        rdr.pod(cfg.tau_r); rdr.pod(cfg.theta_base); rdr.pod(cfg.alpha_f); rdr.pod(cfg.delta_f);
        rdr.pod(cfg.lambda_reset); rdr.pod(cfg.alpha_s); rdr.pod(cfg.eta_c); rdr.pod(cfg.eta_q);
        rdr.pod(cfg.eta_w); rdr.pod(cfg.gamma_decay); rdr.pod(cfg.eta_delta); rdr.pod(cfg.w_max);
        rdr.pod(cfg.W_fanin_max); rdr.pod(cfg.dt_mod); rdr.pod(cfg.tau_u); rdr.pod(cfg.eta_u);
        rdr.pod(cfg.lambda_u); rdr.pod(cfg.u_base); rdr.pod(cfg.M_err);
        rdr.pod(cfg.freeze_plasticity); rdr.pod(cfg.clamp_mod); rdr.pod(cfg.sever_mod_feedback);
        rdr.pod(cfg.scalar_mod); rdr.pod(cfg.shuffle_mod); rdr.pod(cfg.clamp_tau_mod);
        rdr.pod(cfg.clamp_s_transport);
        rdr.pod(cfg.monitor_enabled); rdr.pod(cfg.enable_cycle_detector); rdr.pod(cfg.t_horizon); rdr.pod(cfg.t_novel);
        rdr.pod(cfg.t_silence);
        rdr.str(cfg.variant_name);

        rdr.pod(root_seed); rdr.pod(cond_id); rdr.pod(rng.s);
        stream.deserialize(rdr);
        rdr.pod(counters);
        lineage.deserialize(rdr);
        detector.deserialize(rdr);
        rdr.pod(status);
        rdr.str(stop_witness);
        rdr.pod(proven_cycle_period);
        rdr.pod(max_gen_depth);
        rdr.pod(post_silence_exec);
        rdr.pod(post_silence_max_gen_depth);
        rdr.pod(u_min); rdr.pod(u_max); rdr.pod(u_sum); rdr.pod(u_samples);

        rdr.vec(sign); rdr.vec(pool_id); rdr.vec(a); rdr.vec(f);
        rdr.vec(r0); rdr.vec(r1); rdr.vec(r2); rdr.vec(z_re); rdr.vec(z_im);
        rdr.vec(s_eff); rdr.vec(t_last); rdr.vec(H_a_last); rdr.vec(H_r_last); rdr.vec(Theta_last);
        rdr.vec(ex_fanin_sum); rdr.vec(node_exec_count);
        rdr.vec(row_ptr); rdr.vec(col_idx); rdr.vec(delay); rdr.vec(w);
        rdr.vec(d_re); rdr.vec(d_im); rdr.vec(c_tr); rdr.vec(q_re); rdr.vec(q_im); rdr.vec(edge_t_last);
        for (int c_idx = 0; c_idx < 12; ++c_idx) rdr.vec(channel_nodes[c_idx]);

        rdr.pod(t_now); rdr.pod(H_a); rdr.pod(H_r); rdr.pod(Theta);
        rdr.pod(t_mod_last); rdr.pod(next_mod_tick); rdr.pod(next_seq_id);
        rdr.pod(u); rdr.pod(W_u); rdr.pod(A_pool); rdr.pod(H_a_pool_last); rdr.pod(pool_size);
        rdr.pod(sum_s); rdr.pod(prev_bar_s);

        std::vector<SeprsEvent> evs;
        rdr.vec(evs);
        pq.init(cfg.Q_max);
        for (const auto& ev : evs) pq.push(ev);
        rdr.pod(win_dw_sq); rdr.pod(win_fires); rdr.pod(win_impulses);
        rdr.pod(next_tel_exec); rdr.pod(last_t_tel);
    }
};

} // namespace exp0008
