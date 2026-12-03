#pragma once

#include "common.hpp"
#include "m1_stream.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace exp0008 {

enum class HpfPlasticityVariant : uint32_t {
    V1_PASSIVE_DECAY = 1,
    V2_GROUNDED_LOCAL = 2,
    V3_ENDOGENOUS = 3
};

struct HpfConfig {
    uint32_t N{1000};
    uint32_t D{16};
    double dt{0.05};
    double B_x{1.0};
    double B_R{0.5};
    double B_xi{3.0};
    double B_E{3.0};
    double C_W{1.5};

    double pi_min{0.2};
    double pi_max{5.0};
    double pi_0{1.0};
    double tau_pi{4.0};
    double alpha_pi{0.2};

    double tau_min{0.1}; // strictly > dt
    double tau_max{4.0};
    double tau_pre{0.5};
    double tau_R{4.0};
    double tau_m{2.0};
    double tau_hab{10.0};
    std::array<double, 4> tau_E{2.0, 8.0, 32.0, 128.0};
    std::array<double, 4> w_E{0.4, 0.3, 0.2, 0.1};

    // Modulated coupling parameters (closed)
    double alpha_pi_mod{0.6};
    double beta_pi_mod{0.4};
    double alpha_tau_mod{0.5};
    double beta_tau_mod{0.4};
    double g_R0{0.35};
    double beta_R0{-0.2}, beta_R1{1.0}, beta_R2{0.8};
    double beta_p0{-0.5}, beta_p1{1.0}, beta_p2{0.8}, beta_p3{0.6};
    double sigma_0{0.05};
    double gamma_R{0.5};
    int K_min{1};
    int K_max{4};

    // Plasticity parameters (Step 7)
    HpfPlasticityVariant plasticity_variant{HpfPlasticityVariant::V2_GROUNDED_LOCAL};
    double eta_W{0.02};
    double lambda_W{0.002};
    double eta_V{0.01}; // V alignment active in V1, V2, V3
    double theta_obs{0.5};
    double tau_delta{2.0};
    double alpha_delta{0.85};

    // Fixed modulation matrix U (5x5) and bias b_m (closed)
    std::array<double, 5> b_m{-0.5, -0.5, -0.5, -0.5, -0.5};
    std::array<std::array<double, 5>, 5> U{{
        { 1.5,  0.2,  0.1, -0.2, -0.3},
        { 0.2,  1.5,  0.2, -0.1, -0.3},
        { 0.2,  0.3,  1.5, -0.3, -0.2},
        {-0.1, -0.1,  0.2,  1.5,  0.1},
        {-0.2, -0.2, -0.1,  0.2,  1.5}
    }};

    double clamp_duration{0.15}; // 3 macro-steps per M1 event
    double active_edge_eps{1e-4};

    // Variant / intervention flags
    bool freeze_plasticity{false};
    bool clamp_mod{false};
    bool scalar_mod{false};
    bool shuffle_mod{false};
    bool sever_mod_feedback{false};
    bool homogenize_tau{false};
    bool clamp_tau_mod{false};
    bool norm_scaled_decay{false}; // PI #3: -lambda_W * (||W_i||^2 / C_W^2) * w_old (slows decay at small norm; not restoring homeostasis)
    bool monitor_enabled{true};
    bool enable_cycle_detector{false}; // OFF by default per PI #1
    double t_horizon{5000.0};
    double t_novel{3000.0}; // independent of t_horizon (R2 prefix stability)
    double t_silence{-1.0}; // optional silence cutoff for Track A / seeded-silence fixtures
    std::string variant_name{"V2_default"};
};

class HpfEngine {
public:
    HpfConfig cfg{};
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

    double t_now{0.0};

    // Node SoA arrays
    std::vector<double> x, x_tmp, x_pre, x_hat, u_hat, e_vec;
    std::vector<double> log_pi, pi;
    std::vector<double> tau_0, a_slow, delta_tilde, delta_loc;
    std::vector<double> clamp_val, clamp_until;
    std::vector<uint8_t> is_clamped;
    std::vector<uint32_t> node_active_count;

    // 5D modulation m = [unc, nov, urg, cost, hab]
    std::array<double, 5> m{0.5, 0.5, 0.5, 0.5, 0.5};

    // Incoming CSR for node i: edges e in [in_ptr[i], in_ptr[i+1]) from j = in_src[e] -> i
    // Hot arrays: W, V, R (used in K_int inner loop); Cold arrays: E0..E3 (plasticity tick only)
    std::vector<uint32_t> in_ptr;
    std::vector<uint32_t> in_src;
    std::vector<double> W; // W_{ij} (incoming to i from j)
    std::vector<double> V; // V_{ji} (feedback from i back to j, stored aligned with edge (j->i)!)
    std::vector<double> R; // R_{ij} (fast asymmetric weight)

    // Cold eligibility arrays (4 timescales)
    std::vector<double> E0, E1, E2, E3;

    // Outgoing CSR index map: for node j, out_edge_idx[out_ptr[j]..out_ptr[j+1]) gives edge index e where in_src[e]==j and dst==out_dst[k]
    std::vector<uint32_t> out_ptr;
    std::vector<uint32_t> out_dst;
    std::vector<uint32_t> out_edge_idx;

    // Sensory channel mapping (12 channels -> disjoint node groups)
    std::array<std::vector<uint32_t>, 12> channel_nodes{};

    // Telemetry accumulators (read-only)
    double win_dw_sq{0.0};
    uint64_t next_tel_ticks{20};
    uint64_t n_edges_evaluated{0}; // distinct from threshold-passing n_executed (R3)

    // Optional exact cycle detector ring (OFF by default)
    struct CycleSnap {
        uint64_t hash{0};
        uint64_t step{0};
        std::vector<uint8_t> bytes;
    };
    std::vector<CycleSnap> cycle_ring;
    uint64_t cycle_step{0};

    static inline double sigmoid(double z) noexcept {
        return 1.0 / (1.0 + std::exp(-z));
    }

    inline double phi(double z) const noexcept { return std::tanh(z / cfg.B_x); }
    inline double psi(double z) const noexcept { return std::clamp(z / cfg.B_x, -1.0, 1.0); }

    void init(const HpfConfig& c, uint64_t seed, uint64_t cid, InputMode imode) {
        double t0 = monotonic_now_sec();
        cfg = c;
        root_seed = seed;
        cond_id = cid;
        // R2 paired initialization: topology & initial W,V,tau_0 depend ONLY on (root_seed, 0), NOT cond_id!
        rng.seed(derive_seed(seed, 0ULL, 0x48504633ULL));
        stream.init(imode, seed, 0ULL, cfg.t_horizon, cfg.t_novel, cfg.t_silence);
        counters = WorkCounters{};
        lineage = LineageRingBuffer{};
        detector = OnlineDetector{};
        status = StatusCode::RUNNING;
        stop_witness.clear();
        proven_cycle_period = 0;
        n_edges_evaluated = 0;
        cycle_ring.clear();
        cycle_step = 0;
        t_now = 0.0;

        const uint32_t N = cfg.N;
        const uint32_t D = std::min(cfg.D, N > 1 ? N - 1 : 0);

        x.assign(N, 0.0);
        x_tmp.assign(N, 0.0);
        x_pre.assign(N, 0.0);
        x_hat.assign(N, 0.0);
        u_hat.assign(N, 0.0);
        e_vec.assign(N, 0.0);
        log_pi.assign(N, std::log(cfg.pi_0));
        pi.assign(N, cfg.pi_0);
        tau_0.resize(N);
        double log_sum = 0.0;
        for (uint32_t i = 0; i < N; ++i) {
            double lt = std::log(0.2) + (std::log(1.0) - std::log(0.2)) * rng.next_uniform();
            tau_0[i] = std::exp(lt);
            log_sum += lt;
        }
        if (cfg.homogenize_tau) {
            double geom = std::exp(log_sum / double(N));
            std::fill(tau_0.begin(), tau_0.end(), geom);
        }

        a_slow.assign(N, 0.0);
        delta_tilde.assign(N, 0.0);
        delta_loc.assign(N, 0.0);
        clamp_val.assign(N, 0.0);
        clamp_until.assign(N, -1.0);
        is_clamped.assign(N, 0);
        node_active_count.assign(N, 0);
        m = {0.5, 0.5, 0.5, 0.5, 0.5};

        // Build incoming CSR with D incoming edges per node i
        in_ptr.assign(N + 1, 0);
        const size_t M = size_t(N) * D;
        in_src.resize(M);
        W.resize(M);
        V.resize(M);
        R.assign(M, 0.0);
        E0.assign(M, 0.0);
        E1.assign(M, 0.0);
        E2.assign(M, 0.0);
        E3.assign(M, 0.0);

        std::vector<uint32_t> out_deg(N, 0);
        std::vector<uint32_t> chosen;
        chosen.reserve(D);
        double w_scale = (D > 0) ? (0.6 / std::sqrt(double(D))) : 0.0;
        double v_noise = (D > 0) ? (0.1 / std::sqrt(double(D))) : 0.0;

        for (uint32_t i = 0; i < N; ++i) {
            in_ptr[i] = i * D;
            chosen.clear();
            while (chosen.size() < D) {
                uint32_t j = static_cast<uint32_t>(rng.next_bounded(N));
                if (j == i) continue;
                bool dup = false;
                for (uint32_t u_id : chosen) if (u_id == j) { dup = true; break; }
                if (!dup) chosen.push_back(j);
            }
            std::sort(chosen.begin(), chosen.end());
            double row_n2 = 0.0;
            for (uint32_t k = 0; k < D; ++k) {
                size_t e = size_t(i) * D + k;
                uint32_t j = chosen[k];
                in_src[e] = j;
                out_deg[j]++;
                double wij = w_scale * rng.next_normal();
                W[e] = wij;
                row_n2 += wij * wij;
            }
            double rn = std::sqrt(row_n2);
            if (rn > cfg.C_W && rn > 0.0) {
                double sc = cfg.C_W / rn;
                for (uint32_t k = 0; k < D; ++k) W[size_t(i) * D + k] *= sc;
            }
            for (uint32_t k = 0; k < D; ++k) {
                size_t e = size_t(i) * D + k;
                V[e] = W[e] + v_noise * rng.next_normal();
            }
        }
        in_ptr[N] = static_cast<uint32_t>(M);

        // Build outgoing CSR index
        out_ptr.assign(N + 1, 0);
        for (uint32_t j = 0; j < N; ++j) out_ptr[j + 1] = out_ptr[j] + out_deg[j];
        out_dst.resize(M);
        out_edge_idx.resize(M);
        std::vector<uint32_t> cur = out_ptr;
        for (uint32_t i = 0; i < N; ++i) {
            for (uint32_t e = in_ptr[i]; e < in_ptr[i + 1]; ++e) {
                uint32_t j = in_src[e];
                uint32_t pos = cur[j]++;
                out_dst[pos] = i;
                out_edge_idx[pos] = e;
            }
        }

        // Disjoint sensory channel mapping
        uint32_t per_ch = std::max<uint32_t>(1, std::min<uint32_t>(8, N / 24));
        for (int c_idx = 0; c_idx < 12; ++c_idx) {
            channel_nodes[c_idx].clear();
            for (uint32_t k = 0; k < per_ch; ++k) {
                uint32_t nid = (uint32_t(c_idx) * per_ch + k) % N;
                channel_nodes[c_idx].push_back(nid);
            }
        }

        win_dw_sq = 0.0;
        next_tel_ticks = 20;
        counters.t_init_sec = monotonic_now_sec() - t0;
    }

    // Compute predictions u_hat, x_hat, errors e = x - x_hat from synchronous buffer x_src
    void compute_predictions(const std::vector<double>& x_src) noexcept {
        const uint32_t N = cfg.N;
        const double inv_Bx = 1.0 / cfg.B_x;
        for (uint32_t i = 0; i < N; ++i) {
            double acc = 0.0;
            const uint32_t beg = in_ptr[i];
            const uint32_t end = in_ptr[i + 1];
            for (uint32_t e = beg; e < end; ++e) {
                acc += (W[e] + R[e]) * x_src[in_src[e]];
            }
            u_hat[i] = acc;
            x_hat[i] = cfg.B_x * std::tanh(acc * inv_Bx);
            e_vec[i] = x_src[i] - x_hat[i];
        }
    }

    // Free energy F(x) = 0.5 * sum_i pi_i * e_i^2
    double free_energy(const std::vector<double>& x_src) {
        compute_predictions(x_src);
        double F = 0.0;
        for (uint32_t i = 0; i < cfg.N; ++i) {
            F += 0.5 * pi[i] * e_vec[i] * e_vec[i];
        }
        return F;
    }

    // Exact Gradient-Flow Reference Mode (fixed pi, R, W, V=W^T, sigma_0=0, clamped S)
    // Uses synchronous old-state buffer & exact sech^2 * pi gradient; returns F_after.
    double step_gradient_flow_reference(double h_step) {
        compute_predictions(x);
        const uint32_t N = cfg.N;
        const double inv_Bx = 1.0 / cfg.B_x;
        x_tmp = x;
        for (uint32_t i = 0; i < N; ++i) {
            if (is_clamped[i]) continue;
            double grad = pi[i] * e_vec[i];
            const uint32_t obeg = out_ptr[i];
            const uint32_t oend = out_ptr[i + 1];
            for (uint32_t o = obeg; o < oend; ++o) {
                uint32_t k = out_dst[o];
                uint32_t e = out_edge_idx[o]; // edge (i -> k)
                double th = std::tanh(u_hat[k] * inv_Bx);
                double sech2 = 1.0 - th * th;
                grad -= sech2 * (W[e] + R[e]) * pi[k] * e_vec[k];
            }
            x_tmp[i] = std::clamp(x[i] - (h_step / tau_0[i]) * grad, -cfg.B_x, cfg.B_x);
        }
        x.swap(x_tmp);
        return free_energy(x);
    }

    // Exact 7-step deterministic macro-step t -> t + dt
    void step_macro() {
        const uint32_t N = cfg.N;
        const double dt = cfg.dt;
        const double inv_Bx = 1.0 / cfg.B_x;

        // R2 Causal event boundary: consume ONLY events with ev.t <= t_now (NEVER future events in (t_now, t_now + dt]!)
        M1Event ev;
        while (stream.peek_next(ev) && ev.t <= t_now) {
            stream.pop_next(ev);
            const auto& nodes = channel_nodes[ev.channel % 12];
            for (uint32_t nid : nodes) {
                clamp_val[nid] = std::clamp(ev.value, -cfg.B_x, cfg.B_x);
                clamp_until[nid] = ev.t + cfg.clamp_duration;
            }
        }

        // Step 1: Clamp sensory nodes S
        uint32_t n_clamped = 0;
        for (uint32_t i = 0; i < N; ++i) {
            if (t_now <= clamp_until[i]) {
                is_clamped[i] = 1;
                x[i] = clamp_val[i];
                n_clamped++;
            } else {
                is_clamped[i] = 0;
            }
        }

        // Step 2: Compute u_hat, x_hat, e_i = x_i - x_hat_i
        compute_predictions(x);
        std::vector<double> x_hat_pre_obs = x_hat; // preserve pre-step x_hat for V2 delta_loc

        // Step 3: Update log_pi and pi
        const double lpi_min = std::log(cfg.pi_min);
        const double lpi_max = std::log(cfg.pi_max);
        const double lpi_0 = std::log(cfg.pi_0);
        for (uint32_t i = 0; i < N; ++i) {
            double dlp = (dt / cfg.tau_pi) * (-(log_pi[i] - lpi_0) - cfg.alpha_pi * (e_vec[i] * e_vec[i] - 1.0 / pi[i]));
            log_pi[i] = std::clamp(log_pi[i] + dlp, lpi_min, lpi_max);
            pi[i] = std::exp(log_pi[i]);
        }

        // Step 4: Update a_slow, m(t), and compute modulated parameters
        double sum_unc = 0.0, sum_nov = 0.0, sum_urg = 0.0, sum_hab = 0.0;
        for (uint32_t i = 0; i < N; ++i) {
            a_slow[i] += (dt / cfg.tau_hab) * (-a_slow[i] + std::abs(x[i]) * inv_Bx);
            sum_hab += a_slow[i];
            sum_unc += std::abs(e_vec[i]) * std::sqrt(pi[i]);
            if (is_clamped[i]) {
                sum_nov += std::abs(clamp_val[i] - x_hat[i]);
                sum_urg += std::abs(e_vec[i]);
            }
        }
        int K_int_prev = static_cast<int>(std::lround(cfg.K_min + (cfg.K_max - cfg.K_min) *
                                                      std::clamp(m[2] + 0.5 * m[0] - m[3], 0.0, 1.0)));
        std::array<double, 5> s_vec{};
        s_vec[0] = std::tanh((sum_unc / double(N)) / cfg.B_xi);
        s_vec[1] = (n_clamped > 0) ? std::tanh((sum_nov / double(n_clamped)) / (2.0 * cfg.B_x)) : 0.0;
        s_vec[2] = (n_clamped > 0) ? std::tanh((sum_urg / double(n_clamped)) / cfg.B_x) : 0.0;
        s_vec[3] = std::clamp(double(K_int_prev) / double(cfg.K_max), 0.0, 1.0);
        s_vec[4] = std::tanh(sum_hab / double(N));

        if (!cfg.clamp_mod) {
            std::array<double, 5> m_next = m;
            for (int r = 0; r < 5; ++r) {
                double z = cfg.b_m[r];
                if (!cfg.sever_mod_feedback) {
                    for (int c = 0; c < 5; ++c) z += cfg.U[r][c] * s_vec[c];
                } else {
                    // Only external sensory channels (nov=1, urg=2)
                    z += cfg.U[r][1] * s_vec[1] + cfg.U[r][2] * s_vec[2];
                }
                m_next[r] = std::clamp(m[r] + (dt / cfg.tau_m) * (-m[r] + sigmoid(z)), 0.0, 1.0);
            }
            if (cfg.scalar_mod) {
                double mean_m = 0.2 * (m_next[0] + m_next[1] + m_next[2] + m_next[3] + m_next[4]);
                m_next.fill(mean_m);
            } else if (cfg.shuffle_mod) {
                std::rotate(m_next.begin(), m_next.begin() + 1, m_next.end());
            }
            m = m_next;
        }

        double pi_mod_scale = std::exp(cfg.alpha_pi_mod * (m[0] - 0.5) - cfg.beta_pi_mod * m[4]);
        double tau_mod_scale = cfg.clamp_tau_mod ? 1.0 : std::exp(-cfg.alpha_tau_mod * (m[2] - 0.5) + cfg.beta_tau_mod * m[3]);
        double g_R = cfg.g_R0 * sigmoid(cfg.beta_R0 + cfg.beta_R1 * m[1] - cfg.beta_R2 * m[4]);
        double g_plast = sigmoid(cfg.beta_p0 + cfg.beta_p1 * m[1] + cfg.beta_p2 * m[2] - cfg.beta_p3 * m[3]);
        double sigma_eff = cfg.sigma_0 * (0.1 + m[0] + 0.5 * m[1]);
        int K_int = static_cast<int>(std::lround(cfg.K_min + (cfg.K_max - cfg.K_min) *
                                                 std::clamp(m[2] + 0.5 * m[0] - m[3], 0.0, 1.0)));
        K_int = std::clamp(K_int, cfg.K_min, cfg.K_max);

        // Step 5: Sub-step free x_i K_int times with synchronous old-state buffer & recomputed predictions per inner step
        const double h = dt / double(std::max(1, K_int));
        const double sqrt_h = std::sqrt(h);
        for (int sub = 0; sub < K_int; ++sub) {
            if (sub > 0) compute_predictions(x);
            counters.n_attempted++;
            x_tmp = x;
            for (uint32_t i = 0; i < N; ++i) {
                if (is_clamped[i]) continue;
                double pi_i_eff = std::clamp(pi[i] * pi_mod_scale, cfg.pi_min, cfg.pi_max);
                double tau_i_eff = std::clamp(tau_0[i] * tau_mod_scale, cfg.tau_min, cfg.tau_max);
                double drive = -pi_i_eff * e_vec[i];
                const uint32_t obeg = out_ptr[i];
                const uint32_t oend = out_ptr[i + 1];
                for (uint32_t o = obeg; o < oend; ++o) {
                    uint32_t k = out_dst[o];
                    uint32_t e = out_edge_idx[o]; // edge (i -> k)
                    double pi_k_eff = std::clamp(pi[k] * pi_mod_scale, cfg.pi_min, cfg.pi_max);
                    double th = std::tanh(u_hat[k] * inv_Bx);
                    double sech2 = 1.0 - th * th;
                    double contrib = sech2 * (V[e] + cfg.gamma_R * R[e]) * pi_k_eff * e_vec[k];
                    drive += contrib;
                    n_edges_evaluated++;
                    if (std::abs(contrib) >= cfg.active_edge_eps) {
                        counters.n_executed++;
                        node_active_count[i]++;
                    }
                }
                double noise = (sigma_eff > 0.0) ? (sqrt_h * sigma_eff * rng.next_normal()) : 0.0;
                double x_new = std::clamp(x[i] + (h / tau_i_eff) * drive + noise, -cfg.B_x, cfg.B_x);
                if (!std::isfinite(x_new)) {
                    status = StatusCode::INVALID_NUMERIC;
                    stop_witness = "NaN/Inf in HPF-AE-v3 x state";
                    return;
                }
                x_tmp[i] = x_new;
            }
            x.swap(x_tmp);
        }

        // Recompute final e_vec after relaxation for Step 6 & 7
        compute_predictions(x);

        // Step 6: Update R_ij, x_pre, and cold E_ij^(1..4)
        for (uint32_t i = 0; i < N; ++i) {
            double phi_xi = phi(x[i]);
            double psi_xpre_i = psi(x_pre[i]);
            double xi_plast = std::clamp(e_vec[i] * std::sqrt(pi[i]), -cfg.B_xi, cfg.B_xi);

            const uint32_t beg = in_ptr[i];
            const uint32_t end = in_ptr[i + 1];
            for (uint32_t e = beg; e < end; ++e) {
                uint32_t j = in_src[e];
                if (!cfg.freeze_plasticity) {
                    double dR = (dt / cfg.tau_R) * (-R[e] + g_R * (phi_xi * psi(x_pre[j]) - psi_xpre_i * phi(x[j])));
                    double r_new = std::clamp(R[e] + dR, -cfg.B_R, cfg.B_R);
                    if (r_new != R[e]) {
                        R[e] = r_new;
                        counters.n_plasticity_updates++;
                    }
                }
                double hebb = xi_plast * phi(x_pre[j]);
                E0[e] = std::clamp(E0[e] + (dt / cfg.tau_E[0]) * (-E0[e] + hebb), -cfg.B_E, cfg.B_E);
                E1[e] = std::clamp(E1[e] + (dt / cfg.tau_E[1]) * (-E1[e] + hebb), -cfg.B_E, cfg.B_E);
                E2[e] = std::clamp(E2[e] + (dt / cfg.tau_E[2]) * (-E2[e] + hebb), -cfg.B_E, cfg.B_E);
                E3[e] = std::clamp(E3[e] + (dt / cfg.tau_E[3]) * (-E3[e] + hebb), -cfg.B_E, cfg.B_E);
            }
        }
        for (uint32_t i = 0; i < N; ++i) {
            x_pre[i] += (dt / cfg.tau_pre) * (x[i] - x_pre[i]);
        }

        // Step 7: Update W_ij and V_ji by explicit experimental variant
        if (!cfg.freeze_plasticity) {
            if (cfg.plasticity_variant == HpfPlasticityVariant::V2_GROUNDED_LOCAL) {
                // Propagate local discrepancy delta_tilde (strictly 0 if no prior OBSERVED events)
                std::vector<double> dt_next = delta_tilde;
                for (uint32_t i = 0; i < N; ++i) {
                    if (is_clamped[i]) {
                        double d_obs = std::tanh(std::abs(clamp_val[i] - x_hat_pre_obs[i]) / cfg.theta_obs);
                        delta_loc[i] = d_obs;
                        dt_next[i] = d_obs;
                    } else {
                        double num = 0.0, den = 1e-8;
                        for (uint32_t o = out_ptr[i]; o < out_ptr[i + 1]; ++o) {
                            uint32_t k = out_dst[o];
                            uint32_t e = out_edge_idx[o];
                            double av = std::abs(V[e]);
                            num += av * delta_tilde[k];
                            den += av;
                        }
                        dt_next[i] = delta_tilde[i] + (dt / cfg.tau_delta) * (-delta_tilde[i] + cfg.alpha_delta * (num / den));
                        delta_loc[i] = dt_next[i];
                    }
                }
                delta_tilde.swap(dt_next);
            } else if (cfg.plasticity_variant == HpfPlasticityVariant::V3_ENDOGENOUS) {
                for (uint32_t i = 0; i < N; ++i) {
                    double xi_p = std::clamp(e_vec[i] * std::sqrt(pi[i]), -cfg.B_xi, cfg.B_xi);
                    delta_loc[i] = std::tanh(std::abs(xi_p) / cfg.B_xi);
                }
            }

            for (uint32_t i = 0; i < N; ++i) {
                const uint32_t beg = in_ptr[i];
                const uint32_t end = in_ptr[i + 1];
                double decay_scale = 1.0;
                if (cfg.norm_scaled_decay) {
                    double rn2_old = 0.0;
                    for (uint32_t e = beg; e < end; ++e) rn2_old += W[e] * W[e];
                    decay_scale = rn2_old / std::max(1e-12, cfg.C_W * cfg.C_W);
                }
                double row_n2 = 0.0;
                for (uint32_t e = beg; e < end; ++e) {
                    double w_old = W[e];
                    double w_new = w_old;
                    if (cfg.plasticity_variant == HpfPlasticityVariant::V1_PASSIVE_DECAY) {
                        w_new = (1.0 - dt * cfg.lambda_W * decay_scale) * w_old;
                    } else {
                        double e_comb = cfg.w_E[0] * E0[e] + cfg.w_E[1] * E1[e] + cfg.w_E[2] * E2[e] + cfg.w_E[3] * E3[e];
                        w_new = w_old + dt * (cfg.eta_W * g_plast * delta_loc[i] * e_comb - cfg.lambda_W * decay_scale * w_old);
                    }
                    W[e] = w_new;
                    row_n2 += w_new * w_new;
                }
                double rn = std::sqrt(row_n2);
                if (rn > cfg.C_W && rn > 0.0) {
                    double sc = cfg.C_W / rn;
                    for (uint32_t e = beg; e < end; ++e) W[e] *= sc;
                }
                for (uint32_t e = beg; e < end; ++e) {
                    double v_old = V[e];
                    V[e] = v_old + dt * cfg.eta_V * (W[e] - v_old);
                    double dv = V[e] - v_old;
                    if (dv != 0.0) {
                        win_dw_sq += dv * dv;
                        counters.n_plasticity_updates++;
                    }
                }
            }
        }

        t_now += dt;
        counters.n_ticks++;
        counters.t_sim = t_now;
    }

    void compute_weight_norms(double& W_fro, double& V_fro, double& R_fro, double& mean_abs_W, double& wv_cos) const noexcept {
        double sw = 0.0, sv = 0.0, sr = 0.0, sabsw = 0.0, dot = 0.0;
        for (size_t e = 0; e < W.size(); ++e) {
            sw += W[e] * W[e];
            sv += V[e] * V[e];
            sr += R[e] * R[e];
            sabsw += std::abs(W[e]);
            dot += W[e] * V[e];
        }
        W_fro = std::sqrt(sw);
        V_fro = std::sqrt(sv);
        R_fro = std::sqrt(sr);
        mean_abs_W = W.empty() ? 0.0 : (sabsw / double(W.size()));
        wv_cos = (W_fro > 1e-18 && V_fro > 1e-18) ? (dot / (W_fro * V_fro)) : 0.0;
    }

    // Strict full-developmental-state ABSORBING_EXTINCTION check (PI #1 compliant!)
    bool check_absorbing_extinction() noexcept {
        if (!cfg.monitor_enabled) return false;
        if (cfg.sigma_0 != 0.0) return false;
        if (stream.has_future_events_after(t_now)) return false;

        for (uint32_t i = 0; i < cfg.N; ++i) {
            if (x[i] != 0.0 || x_pre[i] != 0.0 || a_slow[i] != 0.0 || delta_tilde[i] != 0.0) return false;
            if (t_now <= clamp_until[i]) return false;
            if (cfg.alpha_pi != 0.0 && log_pi[i] != std::log(cfg.pi_0)) return false;
        }
        const size_t M = W.size();
        for (size_t e = 0; e < M; ++e) {
            if (R[e] != 0.0) return false;
            if (!cfg.freeze_plasticity) {
                if (cfg.eta_W != 0.0 && (E0[e] != 0.0 || E1[e] != 0.0 || E2[e] != 0.0 || E3[e] != 0.0)) return false;
                if (cfg.lambda_W != 0.0 && W[e] != 0.0) return false;
                if (cfg.eta_V != 0.0 && V[e] != W[e]) return false;
            }
        }
        if (!cfg.clamp_mod) {
            // Check m is at exact fixed point under s(0)
            for (int r = 0; r < 5; ++r) {
                double z = cfg.b_m[r] + cfg.U[r][3] * std::clamp(double(cfg.K_min) / double(cfg.K_max), 0.0, 1.0);
                double m_eq = sigmoid(z);
                if (std::abs(m[r] - m_eq) > 1e-12) return false;
            }
        }
        return true;
    }

    std::vector<uint8_t> canonical_state_bytes() const {
        BinaryWriter wtr;
        wtr.vec(x);
        wtr.vec(x_pre);
        wtr.vec(log_pi);
        wtr.pod(m);
        wtr.vec(a_slow);
        wtr.vec(R);
        wtr.vec(E0); wtr.vec(E1); wtr.vec(E2); wtr.vec(E3);
        wtr.vec(W);
        wtr.vec(V);
        wtr.vec(delta_tilde);
        return wtr.buf;
    }

    void record_telemetry_if_due() {
        if (!cfg.monitor_enabled) return;
        if (counters.n_ticks < next_tel_ticks) return;
        next_tel_ticks = counters.n_ticks + 20;

        TelemetryFrame tf;
        tf.n_executed = counters.n_executed;
        tf.t_sim = t_now;
        double sum_x = 0.0;
        std::array<double, 8> occ{};
        occ.fill(0.0);
        for (uint32_t i = 0; i < cfg.N; ++i) {
            double ax = std::abs(x[i]) / cfg.B_x;
            sum_x += ax;
            int bin = std::min(7, static_cast<int>(ax * 8.0));
            occ[bin] += 1.0;
        }
        for (double& v : occ) v /= double(cfg.N);
        tf.mean_activity = sum_x / double(cfg.N);
        double ent = 0.0;
        for (double p : occ) if (p > 1e-12) ent -= p * std::log(p);
        tf.active_entropy = ent;
        tf.slow_drift_rate = std::sqrt(win_dw_sq) / std::max(1.0, double(cfg.N));
        double mn = 0.0;
        for (double mv : m) mn += (mv - 0.5) * (mv - 0.5);
        tf.mod_norm = std::sqrt(mn);
        lineage.summarize(tf.lineage_unique_ratio, tf.monoculture_top1);
        std::vector<double> act_f(cfg.N);
        for (uint32_t i = 0; i < cfg.N; ++i) act_f[i] = double(node_active_count[i]);
        tf.compute_gini = compute_gini(act_f);

        detector.update(tf, occ);
        win_dw_sq = 0.0;
    }

    void run(uint64_t E_target, double wall_deadline_sec) {
        double t_start = monotonic_now_sec();
        uint64_t iter = 0;
        while (status == StatusCode::RUNNING && counters.n_executed < E_target && t_now < cfg.t_horizon) {
            if ((++iter & 15u) == 0u) {
                if (g_exp0008_stop_flag || monotonic_now_sec() >= wall_deadline_sec) {
                    status = StatusCode::ADMINISTRATIVE_CENSOR;
                    stop_witness = g_exp0008_stop_flag ? "SIGTERM received; clean checkpoint saved" : "Wall deadline reached";
                    break;
                }
            }
            if (check_absorbing_extinction()) {
                status = StatusCode::ABSORBING_EXTINCTION;
                stop_witness = "HPF-AE-v3 certified full-state developmental absorbing extinction";
                break;
            }
            step_macro();
            if (status != StatusCode::RUNNING) break;
            record_telemetry_if_due();

            if (cfg.monitor_enabled && cfg.enable_cycle_detector && cfg.sigma_0 == 0.0 && !stream.has_future_events_after(t_now)) {
                auto bytes = canonical_state_bytes();
                uint64_t h = fnv1a_64(bytes.data(), bytes.size());
                cycle_step++;
                for (const auto& prev : cycle_ring) {
                    if (prev.hash == h && prev.bytes.size() == bytes.size() &&
                        std::memcmp(prev.bytes.data(), bytes.data(), bytes.size()) == 0) {
                        proven_cycle_period = static_cast<uint32_t>(cycle_step - prev.step);
                        status = (proven_cycle_period == 1) ? StatusCode::PROVEN_FIXED_POINT : StatusCode::PROVEN_CYCLE;
                        stop_witness = "HPF-AE-v3 bit-exact memcmp==0 recurrence, period=" + std::to_string(proven_cycle_period);
                        break;
                    }
                }
                if (cycle_ring.size() < 64) cycle_ring.push_back(CycleSnap{h, cycle_step, std::move(bytes)});
            }
        }
        if (status == StatusCode::RUNNING) {
            status = StatusCode::COMPLETED_BUDGET;
            stop_witness = (counters.n_executed >= E_target) ? "Reached E_target" : "Reached t_horizon";
        }
        counters.t_sim_pure_sec += monotonic_now_sec() - t_start;
    }

    std::string state_digest() const {
        SHA256 h;
        h.update_pod(t_now);
        h.update_pod(rng.s);
        h.update_pod(m);
        h.update(x.data(), x.size() * sizeof(double));
        h.update(x_pre.data(), x_pre.size() * sizeof(double));
        h.update(log_pi.data(), log_pi.size() * sizeof(double));
        h.update(a_slow.data(), a_slow.size() * sizeof(double));
        h.update(delta_tilde.data(), delta_tilde.size() * sizeof(double));
        h.update(clamp_val.data(), clamp_val.size() * sizeof(double));
        h.update(clamp_until.data(), clamp_until.size() * sizeof(double));
        h.update(W.data(), W.size() * sizeof(double));
        h.update(V.data(), V.size() * sizeof(double));
        h.update(R.data(), R.size() * sizeof(double));
        h.update(E0.data(), E0.size() * sizeof(double));
        h.update(E1.data(), E1.size() * sizeof(double));
        h.update(E2.data(), E2.size() * sizeof(double));
        h.update(E3.data(), E3.size() * sizeof(double));
        stream.hash_state(h);
        return h.hex_digest();
    }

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
        h.update_pod(n_edges_evaluated);
        return h.hex_digest();
    }

    std::vector<uint8_t> serialize_checkpoint(const std::string& config_hash, const std::string& git_sha) const {
        BinaryWriter wtr;
        wtr.str("HPF_AE_V3");
        wtr.str(config_hash);
        wtr.str(git_sha);
        wtr.pod(cfg.N); wtr.pod(cfg.D); wtr.pod(cfg.dt);
        wtr.pod(cfg.B_x); wtr.pod(cfg.B_R); wtr.pod(cfg.B_xi); wtr.pod(cfg.B_E); wtr.pod(cfg.C_W);
        wtr.pod(cfg.pi_min); wtr.pod(cfg.pi_max); wtr.pod(cfg.pi_0); wtr.pod(cfg.tau_pi); wtr.pod(cfg.alpha_pi);
        wtr.pod(cfg.tau_min); wtr.pod(cfg.tau_max); wtr.pod(cfg.tau_pre); wtr.pod(cfg.tau_R);
        wtr.pod(cfg.tau_m); wtr.pod(cfg.tau_hab); wtr.pod(cfg.tau_E); wtr.pod(cfg.w_E);
        wtr.pod(cfg.alpha_pi_mod); wtr.pod(cfg.beta_pi_mod); wtr.pod(cfg.alpha_tau_mod); wtr.pod(cfg.beta_tau_mod);
        wtr.pod(cfg.g_R0); wtr.pod(cfg.beta_R0); wtr.pod(cfg.beta_R1); wtr.pod(cfg.beta_R2);
        wtr.pod(cfg.beta_p0); wtr.pod(cfg.beta_p1); wtr.pod(cfg.beta_p2); wtr.pod(cfg.beta_p3);
        wtr.pod(cfg.sigma_0); wtr.pod(cfg.gamma_R); wtr.pod(cfg.K_min); wtr.pod(cfg.K_max);
        wtr.pod(cfg.plasticity_variant); wtr.pod(cfg.eta_W); wtr.pod(cfg.lambda_W); wtr.pod(cfg.eta_V);
        wtr.pod(cfg.theta_obs); wtr.pod(cfg.tau_delta); wtr.pod(cfg.alpha_delta);
        wtr.pod(cfg.b_m); wtr.pod(cfg.U); wtr.pod(cfg.clamp_duration); wtr.pod(cfg.active_edge_eps);
        wtr.pod(cfg.freeze_plasticity); wtr.pod(cfg.clamp_mod); wtr.pod(cfg.scalar_mod);
        wtr.pod(cfg.shuffle_mod); wtr.pod(cfg.sever_mod_feedback); wtr.pod(cfg.homogenize_tau);
        wtr.pod(cfg.clamp_tau_mod); wtr.pod(cfg.norm_scaled_decay);
        wtr.pod(cfg.monitor_enabled); wtr.pod(cfg.enable_cycle_detector);
        wtr.pod(cfg.t_horizon); wtr.pod(cfg.t_novel); wtr.pod(cfg.t_silence); wtr.str(cfg.variant_name);

        wtr.pod(root_seed); wtr.pod(cond_id); wtr.pod(rng.s);
        stream.serialize(wtr);
        wtr.pod(counters); lineage.serialize(wtr); detector.serialize(wtr);
        wtr.pod(status); wtr.str(stop_witness); wtr.pod(proven_cycle_period); wtr.pod(n_edges_evaluated);
        wtr.pod(t_now); wtr.pod(m);
        wtr.vec(x); wtr.vec(x_pre); wtr.vec(log_pi); wtr.vec(pi); wtr.vec(tau_0);
        wtr.vec(a_slow); wtr.vec(delta_tilde); wtr.vec(delta_loc);
        wtr.vec(clamp_val); wtr.vec(clamp_until); wtr.vec(is_clamped); wtr.vec(node_active_count);
        wtr.vec(in_ptr); wtr.vec(in_src); wtr.vec(W); wtr.vec(V); wtr.vec(R);
        wtr.vec(E0); wtr.vec(E1); wtr.vec(E2); wtr.vec(E3);
        wtr.vec(out_ptr); wtr.vec(out_dst); wtr.vec(out_edge_idx);
        for (int c_idx = 0; c_idx < 12; ++c_idx) wtr.vec(channel_nodes[c_idx]);
        wtr.pod(win_dw_sq); wtr.pod(next_tel_ticks);
        return wtr.buf;
    }

    void deserialize_checkpoint(const std::vector<uint8_t>& buf, std::string* out_cfg_hash = nullptr, std::string* out_git_sha = nullptr) {
        BinaryReader rdr{buf.data(), buf.size(), 0};
        std::string tag, chash, gsha;
        rdr.str(tag);
        if (tag != "HPF_AE_V3") throw std::runtime_error("Checkpoint substrate mismatch: " + tag);
        rdr.str(chash); rdr.str(gsha);
        if (out_cfg_hash) *out_cfg_hash = chash;
        if (out_git_sha) *out_git_sha = gsha;

        rdr.pod(cfg.N); rdr.pod(cfg.D); rdr.pod(cfg.dt);
        rdr.pod(cfg.B_x); rdr.pod(cfg.B_R); rdr.pod(cfg.B_xi); rdr.pod(cfg.B_E); rdr.pod(cfg.C_W);
        rdr.pod(cfg.pi_min); rdr.pod(cfg.pi_max); rdr.pod(cfg.pi_0); rdr.pod(cfg.tau_pi); rdr.pod(cfg.alpha_pi);
        rdr.pod(cfg.tau_min); rdr.pod(cfg.tau_max); rdr.pod(cfg.tau_pre); rdr.pod(cfg.tau_R);
        rdr.pod(cfg.tau_m); rdr.pod(cfg.tau_hab); rdr.pod(cfg.tau_E); rdr.pod(cfg.w_E);
        rdr.pod(cfg.alpha_pi_mod); rdr.pod(cfg.beta_pi_mod); rdr.pod(cfg.alpha_tau_mod); rdr.pod(cfg.beta_tau_mod);
        rdr.pod(cfg.g_R0); rdr.pod(cfg.beta_R0); rdr.pod(cfg.beta_R1); rdr.pod(cfg.beta_R2);
        rdr.pod(cfg.beta_p0); rdr.pod(cfg.beta_p1); rdr.pod(cfg.beta_p2); rdr.pod(cfg.beta_p3);
        rdr.pod(cfg.sigma_0); rdr.pod(cfg.gamma_R); rdr.pod(cfg.K_min); rdr.pod(cfg.K_max);
        rdr.pod(cfg.plasticity_variant); rdr.pod(cfg.eta_W); rdr.pod(cfg.lambda_W); rdr.pod(cfg.eta_V);
        rdr.pod(cfg.theta_obs); rdr.pod(cfg.tau_delta); rdr.pod(cfg.alpha_delta);
        rdr.pod(cfg.b_m); rdr.pod(cfg.U); rdr.pod(cfg.clamp_duration); rdr.pod(cfg.active_edge_eps);
        rdr.pod(cfg.freeze_plasticity); rdr.pod(cfg.clamp_mod); rdr.pod(cfg.scalar_mod);
        rdr.pod(cfg.shuffle_mod); rdr.pod(cfg.sever_mod_feedback); rdr.pod(cfg.homogenize_tau);
        rdr.pod(cfg.clamp_tau_mod); rdr.pod(cfg.norm_scaled_decay);
        rdr.pod(cfg.monitor_enabled); rdr.pod(cfg.enable_cycle_detector);
        rdr.pod(cfg.t_horizon); rdr.pod(cfg.t_novel); rdr.pod(cfg.t_silence); rdr.str(cfg.variant_name);

        rdr.pod(root_seed); rdr.pod(cond_id); rdr.pod(rng.s);
        stream.deserialize(rdr);
        rdr.pod(counters); lineage.deserialize(rdr); detector.deserialize(rdr);
        rdr.pod(status); rdr.str(stop_witness); rdr.pod(proven_cycle_period); rdr.pod(n_edges_evaluated);
        rdr.pod(t_now); rdr.pod(m);
        rdr.vec(x); rdr.vec(x_pre); rdr.vec(log_pi); rdr.vec(pi); rdr.vec(tau_0);
        rdr.vec(a_slow); rdr.vec(delta_tilde); rdr.vec(delta_loc);
        rdr.vec(clamp_val); rdr.vec(clamp_until); rdr.vec(is_clamped); rdr.vec(node_active_count);
        rdr.vec(in_ptr); rdr.vec(in_src); rdr.vec(W); rdr.vec(V); rdr.vec(R);
        rdr.vec(E0); rdr.vec(E1); rdr.vec(E2); rdr.vec(E3);
        rdr.vec(out_ptr); rdr.vec(out_dst); rdr.vec(out_edge_idx);
        for (int c_idx = 0; c_idx < 12; ++c_idx) rdr.vec(channel_nodes[c_idx]);
        rdr.pod(win_dw_sq); rdr.pod(next_tel_ticks);

        x_tmp.assign(cfg.N, 0.0);
        x_hat.assign(cfg.N, 0.0);
        u_hat.assign(cfg.N, 0.0);
        e_vec.assign(cfg.N, 0.0);
    }
};

} // namespace exp0008
