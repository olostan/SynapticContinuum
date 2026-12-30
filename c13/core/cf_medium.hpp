#pragma once
// Campaign 13 — Continuum-F Host Facade
// Manages GPU memory, event-queue swapping, passive physical-time awareness,
// and crash-safe bit-exact full-state binary checkpointing ("CF01" v1).

#include "cf_math.cuh"
#include "cf_types.hpp"
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace cf {

// Defined in cf_kernels.cu
void launch_init_field(DeviceFieldSoA f, uint32_t seed);
void launch_sensory_step(DeviceFieldSoA f, MediumConfig cfg);
void launch_endo_event_step(DeviceFieldSoA f, MediumConfig cfg, int active_len);
void launch_clear_queue_flags(DeviceFieldSoA f, int next_len);
void launch_passive_physical_time(DeviceFieldSoA f, float dt_sec, float tau_sec);

static inline void ck(cudaError_t err, const char* msg) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "[CF CUDA ERROR] %s: %s\n", msg, cudaGetErrorString(err));
        std::exit(2);
    }
}

// Host snapshot of full medium state (used for strictly read-only observatory probes & checkpointing)
struct HostSnapshot {
    int K = 0;
    std::vector<float> s, L, R_mat, b, center, h, omega_dir, lens_q, lens_w, gate_w;
    std::vector<float> anc_x, anc_y, kappa, rho, doubt, trace_err, tension, sig;
    std::vector<int> twin_idx, anc_count, rel_src, rel_dst, nbrs, q_curr;
    std::vector<uint8_t> role, grounded;
    std::vector<uint32_t> rng;
    int q_curr_len = 0;
    double elapsed_physical_sec = 0.0;
    uint64_t total_obs = 0;
    uint64_t total_endo_rounds = 0;
    uint64_t total_endo_active_updates = 0;
};

class ContinuumF {
public:
    MediumConfig cfg;
    DeviceFieldSoA d;
    double elapsed_physical_sec = 0.0;
    uint64_t total_obs = 0;
    uint64_t total_endo_rounds = 0;
    uint64_t total_endo_active_updates = 0;

    explicit ContinuumF(MediumConfig c) : cfg(c) {
        d.K = cfg.K;
        int K = cfg.K;
        ck(cudaMalloc(&d.s, K * sizeof(float)), "alloc s");
        ck(cudaMalloc(&d.L, K * D * R * sizeof(float)), "alloc L");
        ck(cudaMalloc(&d.R_mat, K * D * R * sizeof(float)), "alloc R");
        ck(cudaMalloc(&d.s_next, K * sizeof(float)), "alloc s_next");
        ck(cudaMalloc(&d.L_next, K * D * R * sizeof(float)), "alloc L_next");
        ck(cudaMalloc(&d.R_next, K * D * R * sizeof(float)), "alloc R_next");
        ck(cudaMalloc(&d.b, K * D * sizeof(float)), "alloc b");
        ck(cudaMalloc(&d.center, K * D * sizeof(float)), "alloc center");
        ck(cudaMalloc(&d.h, K * D * sizeof(float)), "alloc h");
        ck(cudaMalloc(&d.omega_dir, K * D * sizeof(float)), "alloc omega");
        ck(cudaMalloc(&d.lens_q, K * D * sizeof(float)), "alloc lens_q");
        ck(cudaMalloc(&d.lens_w, K * sizeof(float)), "alloc lens_w");
        ck(cudaMalloc(&d.gate_w, K * D * sizeof(float)), "alloc gate_w");
        ck(cudaMalloc(&d.twin_idx, K * sizeof(int)), "alloc twin_idx");
        ck(cudaMalloc(&d.anc_x, K * N_ANC * D * sizeof(float)), "alloc anc_x");
        ck(cudaMalloc(&d.anc_y, K * N_ANC * D * sizeof(float)), "alloc anc_y");
        ck(cudaMalloc(&d.anc_count, K * sizeof(int)), "alloc anc_count");
        ck(cudaMalloc(&d.kappa, K * sizeof(float)), "alloc kappa");
        ck(cudaMalloc(&d.rho, K * sizeof(float)), "alloc rho");
        ck(cudaMalloc(&d.doubt, K * sizeof(float)), "alloc doubt");
        ck(cudaMalloc(&d.trace_err, K * sizeof(float)), "alloc trace_err");
        ck(cudaMalloc(&d.tension, K * sizeof(float)), "alloc tension");
        ck(cudaMalloc(&d.sig, K * SIG_DIM * sizeof(float)), "alloc sig");
        ck(cudaMalloc(&d.role, K * sizeof(uint8_t)), "alloc role");
        ck(cudaMalloc(&d.grounded, K * sizeof(uint8_t)), "alloc grounded");
        ck(cudaMalloc(&d.rel_src, K * sizeof(int)), "alloc rel_src");
        ck(cudaMalloc(&d.rel_dst, K * sizeof(int)), "alloc rel_dst");
        ck(cudaMalloc(&d.nbrs, K * DEG * sizeof(int)), "alloc nbrs");
        ck(cudaMalloc(&d.q_curr, K * sizeof(int)), "alloc q_curr");
        ck(cudaMalloc(&d.q_next, K * sizeof(int)), "alloc q_next");
        ck(cudaMalloc(&d.q_curr_len, sizeof(int)), "alloc q_curr_len");
        ck(cudaMalloc(&d.q_next_len, sizeof(int)), "alloc q_next_len");
        ck(cudaMalloc(&d.in_next_q, K * sizeof(int)), "alloc in_next_q");
        ck(cudaMalloc(&d.dirty, K * sizeof(uint8_t)), "alloc dirty");
        ck(cudaMalloc(&d.d_obs_x, D * sizeof(float)), "alloc d_obs_x");
        ck(cudaMalloc(&d.d_obs_y, D * sizeof(float)), "alloc d_obs_y");
        ck(cudaMalloc(&d.d_rng, K * sizeof(uint32_t)), "alloc d_rng");

        ck(cudaMemset(d.q_curr_len, 0, sizeof(int)), "zero q_curr_len");
        ck(cudaMemset(d.q_next_len, 0, sizeof(int)), "zero q_next_len");
        launch_init_field(d, cfg.seed);
        ck(cudaDeviceSynchronize(), "init sync");
    }

    ~ContinuumF() {
        cudaFree(d.s); cudaFree(d.L); cudaFree(d.R_mat);
        cudaFree(d.s_next); cudaFree(d.L_next); cudaFree(d.R_next);
        cudaFree(d.b); cudaFree(d.center); cudaFree(d.h);
        cudaFree(d.omega_dir); cudaFree(d.lens_q); cudaFree(d.lens_w);
        cudaFree(d.gate_w); cudaFree(d.twin_idx);
        cudaFree(d.anc_x); cudaFree(d.anc_y); cudaFree(d.anc_count);
        cudaFree(d.kappa); cudaFree(d.rho); cudaFree(d.doubt);
        cudaFree(d.trace_err); cudaFree(d.tension); cudaFree(d.sig);
        cudaFree(d.role); cudaFree(d.grounded);
        cudaFree(d.rel_src); cudaFree(d.rel_dst); cudaFree(d.nbrs);
        cudaFree(d.q_curr); cudaFree(d.q_next);
        cudaFree(d.q_curr_len); cudaFree(d.q_next_len);
        cudaFree(d.in_next_q); cudaFree(d.dirty);
        cudaFree(d.d_obs_x); cudaFree(d.d_obs_y); cudaFree(d.d_rng);
    }

    // Feed one raw world observation (x_t, y_t) — ZERO domain labels, ZERO hints!
    void observe(const float* x, const float* y) {
        ck(cudaMemcpy(d.d_obs_x, x, D * sizeof(float), cudaMemcpyHostToDevice), "h2d x");
        ck(cudaMemcpy(d.d_obs_y, y, D * sizeof(float), cudaMemcpyHostToDevice), "h2d y");
        launch_sensory_step(d, cfg);
        // Merge newly enqueued items from q_next into q_curr
        swap_event_queues_if_needed();
        total_obs++;
    }

    // Execute one strictly event-driven endogenous round; returns active units processed (0 = genuine quiet!)
    int step_endogenous() {
        int qlen = 0;
        ck(cudaMemcpy(&qlen, d.q_curr_len, sizeof(int), cudaMemcpyDeviceToHost), "d2h q_curr_len");
        if (qlen <= 0) return 0;
        if (qlen > d.K) qlen = d.K;

        ck(cudaMemset(d.q_next_len, 0, sizeof(int)), "zero q_next_len");
        launch_endo_event_step(d, cfg, qlen);

        int next_len = 0;
        ck(cudaMemcpy(&next_len, d.q_next_len, sizeof(int), cudaMemcpyDeviceToHost), "d2h q_next_len");
        if (next_len > d.K) next_len = d.K;
        if (next_len > 0) {
            launch_clear_queue_flags(d, next_len);
            ck(cudaMemcpy(d.q_curr, d.q_next, next_len * sizeof(int), cudaMemcpyDeviceToDevice), "swap q");
        }
        ck(cudaMemcpy(d.q_curr_len, &next_len, sizeof(int), cudaMemcpyHostToDevice), "set q_curr_len");
        total_endo_rounds++;
        total_endo_active_updates += (uint64_t)qlen;
        return qlen;
    }

    void swap_event_queues_if_needed() {
        int next_len = 0;
        ck(cudaMemcpy(&next_len, d.q_next_len, sizeof(int), cudaMemcpyDeviceToHost), "d2h next_len");
        if (next_len > 0) {
            if (next_len > d.K) next_len = d.K;
            launch_clear_queue_flags(d, next_len);
            ck(cudaMemcpy(d.q_curr, d.q_next, next_len * sizeof(int), cudaMemcpyDeviceToDevice), "obs->q_curr");
            ck(cudaMemcpy(d.q_curr_len, &next_len, sizeof(int), cudaMemcpyHostToDevice), "set qlen");
            ck(cudaMemset(d.q_next_len, 0, sizeof(int)), "zero q_next_len");
        }
    }

    // Passive external physical-time awareness (<= 1 Hz). NEVER triggers or schedules cognitive work!
    void observe_physical_time(float dt_sec) {
        if (dt_sec <= 0.0f) return;
        elapsed_physical_sec += (double)dt_sec;
        launch_passive_physical_time(d, dt_sec, cfg.passive_trace_tau);
    }

    // Strictly read-only snapshot copy to host (ZERO mutation of device state!)
    HostSnapshot snapshot_ro() const {
        ck(cudaDeviceSynchronize(), "snapshot sync");
        HostSnapshot h;
        int K = d.K;
        h.K = K;
        auto pull = [](auto& vec, const auto* dev, size_t n) {
            vec.resize(n);
            ck(cudaMemcpy(vec.data(), dev, n * sizeof(vec[0]), cudaMemcpyDeviceToHost), "d2h snap");
        };
        pull(h.s, d.s, K);
        pull(h.L, d.L, (size_t)K * D * R);
        pull(h.R_mat, d.R_mat, (size_t)K * D * R);
        pull(h.b, d.b, (size_t)K * D);
        pull(h.center, d.center, (size_t)K * D);
        pull(h.h, d.h, (size_t)K * D);
        pull(h.omega_dir, d.omega_dir, (size_t)K * D);
        pull(h.lens_q, d.lens_q, (size_t)K * D);
        pull(h.lens_w, d.lens_w, K);
        pull(h.gate_w, d.gate_w, (size_t)K * D);
        pull(h.anc_x, d.anc_x, (size_t)K * N_ANC * D);
        pull(h.anc_y, d.anc_y, (size_t)K * N_ANC * D);
        pull(h.kappa, d.kappa, K);
        pull(h.rho, d.rho, K);
        pull(h.doubt, d.doubt, K);
        pull(h.trace_err, d.trace_err, K);
        pull(h.tension, d.tension, K);
        pull(h.sig, d.sig, (size_t)K * SIG_DIM);
        pull(h.twin_idx, d.twin_idx, K);
        pull(h.anc_count, d.anc_count, K);
        pull(h.rel_src, d.rel_src, K);
        pull(h.rel_dst, d.rel_dst, K);
        pull(h.nbrs, d.nbrs, (size_t)K * DEG);
        pull(h.q_curr, d.q_curr, K);
        pull(h.role, d.role, K);
        pull(h.grounded, d.grounded, K);
        pull(h.rng, d.d_rng, K);
        ck(cudaMemcpy(&h.q_curr_len, d.q_curr_len, sizeof(int), cudaMemcpyDeviceToHost), "d2h qlen");
        h.elapsed_physical_sec = elapsed_physical_sec;
        h.total_obs = total_obs;
        h.total_endo_rounds = total_endo_rounds;
        h.total_endo_active_updates = total_endo_active_updates;
        return h;
    }

    // Crash-safe full-state binary checkpoint save (zero rejuvenation on reload!)
    bool save_checkpoint(const std::string& path) const {
        HostSnapshot h = snapshot_ro();
        std::string tmp = path + ".tmp";
        std::ofstream f(tmp, std::ios::binary);
        if (!f) return false;
        auto wr = [&](const void* p, size_t bytes) { f.write(reinterpret_cast<const char*>(p), bytes); };
        auto wrv = [&](const auto& v) { wr(v.data(), v.size() * sizeof(v[0])); };
        uint32_t magic = CKPT_MAGIC, ver = CKPT_VERSION;
        wr(&magic, 4); wr(&ver, 4); wr(&h.K, 4); wr(&h.q_curr_len, 4);
        wr(&h.elapsed_physical_sec, 8);
        wr(&h.total_obs, 8); wr(&h.total_endo_rounds, 8); wr(&h.total_endo_active_updates, 8);
        wrv(h.s); wrv(h.L); wrv(h.R_mat); wrv(h.b); wrv(h.center); wrv(h.h);
        wrv(h.omega_dir); wrv(h.lens_q); wrv(h.lens_w); wrv(h.gate_w);
        wrv(h.anc_x); wrv(h.anc_y); wrv(h.kappa); wrv(h.rho); wrv(h.doubt);
        wrv(h.trace_err); wrv(h.tension); wrv(h.sig);
        wrv(h.twin_idx); wrv(h.anc_count); wrv(h.rel_src); wrv(h.rel_dst);
        wrv(h.nbrs); wrv(h.q_curr); wrv(h.role); wrv(h.grounded); wrv(h.rng);
        f.flush();
        bool ok = f.good();
        f.close();
        if (ok) std::rename(tmp.c_str(), path.c_str());
        return ok;
    }

    bool load_checkpoint(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        auto rd = [&](void* p, size_t bytes) -> bool {
            f.read(reinterpret_cast<char*>(p), bytes);
            return (bool)f;
        };
        uint32_t magic = 0, ver = 0;
        int K_in = 0, qlen_in = 0;
        if (!rd(&magic, 4) || !rd(&ver, 4) || !rd(&K_in, 4) || !rd(&qlen_in, 4)) return false;
        if (magic != CKPT_MAGIC || ver != CKPT_VERSION || K_in != d.K) return false;
        if (!rd(&elapsed_physical_sec, 8) || !rd(&total_obs, 8) ||
            !rd(&total_endo_rounds, 8) || !rd(&total_endo_active_updates, 8)) return false;

        int K = d.K;
        auto push = [&](auto* dev, size_t n) -> bool {
            using T = std::remove_pointer_t<decltype(dev)>;
            std::vector<T> buf(n);
            if (!rd(buf.data(), n * sizeof(T))) return false;
            ck(cudaMemcpy(dev, buf.data(), n * sizeof(T), cudaMemcpyHostToDevice), "h2d ckpt");
            return true;
        };
        bool ok = push(d.s, K) && push(d.L, (size_t)K * D * R) && push(d.R_mat, (size_t)K * D * R) &&
                  push(d.b, (size_t)K * D) && push(d.center, (size_t)K * D) && push(d.h, (size_t)K * D) &&
                  push(d.omega_dir, (size_t)K * D) && push(d.lens_q, (size_t)K * D) && push(d.lens_w, K) &&
                  push(d.gate_w, (size_t)K * D) && push(d.anc_x, (size_t)K * N_ANC * D) &&
                  push(d.anc_y, (size_t)K * N_ANC * D) && push(d.kappa, K) && push(d.rho, K) &&
                  push(d.doubt, K) && push(d.trace_err, K) && push(d.tension, K) &&
                  push(d.sig, (size_t)K * SIG_DIM) && push(d.twin_idx, K) && push(d.anc_count, K) &&
                  push(d.rel_src, K) && push(d.rel_dst, K) && push(d.nbrs, (size_t)K * DEG) &&
                  push(d.q_curr, K) && push(d.role, K) && push(d.grounded, K) && push(d.d_rng, K);
        if (!ok) return false;
        // Mirror active double buffers
        ck(cudaMemcpy(d.s_next, d.s, K * sizeof(float), cudaMemcpyDeviceToDevice), "sync s_next");
        ck(cudaMemcpy(d.L_next, d.L, (size_t)K * D * R * sizeof(float), cudaMemcpyDeviceToDevice), "sync L_next");
        ck(cudaMemcpy(d.R_next, d.R_mat, (size_t)K * D * R * sizeof(float), cudaMemcpyDeviceToDevice), "sync R_next");
        ck(cudaMemcpy(d.q_curr_len, &qlen_in, sizeof(int), cudaMemcpyHostToDevice), "set qlen");
        ck(cudaMemset(d.q_next_len, 0, sizeof(int)), "zero q_next_len");
        ck(cudaMemset(d.in_next_q, 0, K * sizeof(int)), "zero in_next_q");
        ck(cudaMemset(d.dirty, 0, K * sizeof(uint8_t)), "zero dirty");
        ck(cudaDeviceSynchronize(), "load sync");
        return true;
    }
};

} // namespace cf
