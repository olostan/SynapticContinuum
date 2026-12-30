#pragma once
// Campaign 13 — Continuum-F Host Facade (Hardened v2)
// Manages GPU memory, lossless deduplicated pointer-swapped event queue,
// strict 2-phase barrier-separated endogenous execution, passive physical-time awareness,
// and config-verified, fail-closed full-state binary checkpointing ("CF01" v2).

#include "cf_math.cuh"
#include "cf_types.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

namespace cf {

// Defined in cf_kernels.cu
void launch_init_field(DeviceFieldSoA f, uint32_t seed);
void launch_sensory_step(DeviceFieldSoA f, MediumConfig cfg);
void launch_endo_phase1(DeviceFieldSoA f, MediumConfig cfg, int active_len);
void launch_endo_phase2(DeviceFieldSoA f, int active_len, int next_len);
void launch_passive_physical_time(DeviceFieldSoA f, float dt_sec, float tau_sec);

static inline void ck(cudaError_t err, const char* msg) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "[CF CUDA ERROR] %s: %s\n", msg, cudaGetErrorString(err));
        std::exit(2);
    }
}

// Host snapshot of complete consequential medium state (used for read-only observatory & checkpointing)
struct HostSnapshot {
    MediumConfig cfg;
    int K = 0;
    std::vector<float> s, L, R_mat, b, center, h, omega_dir, lens_q, lens_w, gate_w;
    std::vector<float> anc_x, anc_y, kappa, rho, doubt, trace_err, tension, sig;
    std::vector<int> twin_idx, anc_count, rel_src, rel_dst, nbrs;
    std::vector<int> q_curr_prefix; // exact meaningful prefix q_curr[0..q_curr_len-1]
    std::vector<int> in_curr_q;
    std::vector<uint8_t> role, grounded;
    std::vector<uint32_t> rng;
    int q_curr_len = 0;
    double elapsed_physical_sec = 0.0;
    uint64_t total_obs = 0;
    uint64_t total_endo_rounds = 0;
    uint64_t total_endo_active_updates = 0;
    uint64_t capacity_exhausted_events = 0;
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
        ck(cudaMalloc(&d.L, (size_t)K * D * R * sizeof(float)), "alloc L");
        ck(cudaMalloc(&d.R_mat, (size_t)K * D * R * sizeof(float)), "alloc R");
        ck(cudaMalloc(&d.b, (size_t)K * D * sizeof(float)), "alloc b");
        ck(cudaMalloc(&d.center, (size_t)K * D * sizeof(float)), "alloc center");
        ck(cudaMalloc(&d.h, (size_t)K * D * sizeof(float)), "alloc h");
        ck(cudaMalloc(&d.omega_dir, (size_t)K * D * sizeof(float)), "alloc omega");
        ck(cudaMalloc(&d.lens_q, (size_t)K * D * sizeof(float)), "alloc lens_q");
        ck(cudaMalloc(&d.lens_w, K * sizeof(float)), "alloc lens_w");
        ck(cudaMalloc(&d.gate_w, (size_t)K * D * sizeof(float)), "alloc gate_w");
        ck(cudaMalloc(&d.twin_idx, K * sizeof(int)), "alloc twin_idx");
        ck(cudaMalloc(&d.anc_x, (size_t)K * N_ANC * D * sizeof(float)), "alloc anc_x");
        ck(cudaMalloc(&d.anc_y, (size_t)K * N_ANC * D * sizeof(float)), "alloc anc_y");
        ck(cudaMalloc(&d.anc_count, K * sizeof(int)), "alloc anc_count");
        ck(cudaMalloc(&d.kappa, K * sizeof(float)), "alloc kappa");
        ck(cudaMalloc(&d.rho, K * sizeof(float)), "alloc rho");
        ck(cudaMalloc(&d.doubt, K * sizeof(float)), "alloc doubt");
        ck(cudaMalloc(&d.trace_err, K * sizeof(float)), "alloc trace_err");
        ck(cudaMalloc(&d.tension, K * sizeof(float)), "alloc tension");
        ck(cudaMalloc(&d.sig, (size_t)K * SIG_DIM * sizeof(float)), "alloc sig");
        ck(cudaMalloc(&d.role, K * sizeof(uint8_t)), "alloc role");
        ck(cudaMalloc(&d.grounded, K * sizeof(uint8_t)), "alloc grounded");
        ck(cudaMalloc(&d.rel_src, K * sizeof(int)), "alloc rel_src");
        ck(cudaMalloc(&d.rel_dst, K * sizeof(int)), "alloc rel_dst");
        ck(cudaMalloc(&d.nbrs, (size_t)K * DEG * sizeof(int)), "alloc nbrs");

        // Phase-1 staging buffers
        ck(cudaMalloc(&d.s_next, K * sizeof(float)), "alloc s_next");
        ck(cudaMalloc(&d.L_next, (size_t)K * D * R * sizeof(float)), "alloc L_next");
        ck(cudaMalloc(&d.R_next, (size_t)K * D * R * sizeof(float)), "alloc R_next");
        ck(cudaMalloc(&d.lens_q_next, (size_t)K * D * sizeof(float)), "alloc lens_q_next");
        ck(cudaMalloc(&d.lens_w_next, K * sizeof(float)), "alloc lens_w_next");
        ck(cudaMalloc(&d.kappa_next, K * sizeof(float)), "alloc kappa_next");
        ck(cudaMalloc(&d.doubt_next, K * sizeof(float)), "alloc doubt_next");
        ck(cudaMalloc(&d.tension_next, K * sizeof(float)), "alloc tension_next");
        ck(cudaMalloc(&d.nbr4_next, K * sizeof(int)), "alloc nbr4_next");
        ck(cudaMalloc(&d.nbr9_next, K * sizeof(int)), "alloc nbr9_next");
        ck(cudaMalloc(&d.spawn_src, K * sizeof(int)), "alloc spawn_src");
        ck(cudaMalloc(&d.spawn_dst, K * sizeof(int)), "alloc spawn_dst");
        ck(cudaMalloc(&d.spawn_claimed, K * sizeof(int)), "alloc spawn_claimed");
        ck(cudaMalloc(&d.dirty, K * sizeof(uint8_t)), "alloc dirty");

        // Lossless deduplicated double-buffered event queues
        ck(cudaMalloc(&d.q_curr, K * sizeof(int)), "alloc q_curr");
        ck(cudaMalloc(&d.q_next, K * sizeof(int)), "alloc q_next");
        ck(cudaMalloc(&d.q_curr_len, sizeof(int)), "alloc q_curr_len");
        ck(cudaMalloc(&d.q_next_len, sizeof(int)), "alloc q_next_len");
        ck(cudaMalloc(&d.in_curr_q, K * sizeof(int)), "alloc in_curr_q");
        ck(cudaMalloc(&d.in_next_q, K * sizeof(int)), "alloc in_next_q");

        ck(cudaMalloc(&d.d_obs_x, D * sizeof(float)), "alloc d_obs_x");
        ck(cudaMalloc(&d.d_obs_y, D * sizeof(float)), "alloc d_obs_y");
        ck(cudaMalloc(&d.d_rng, K * sizeof(uint32_t)), "alloc d_rng");
        ck(cudaMalloc(&d.d_cap_exhausted, sizeof(uint64_t)), "alloc d_cap_exhausted");

        ck(cudaMemset(d.q_curr_len, 0, sizeof(int)), "zero q_curr_len");
        ck(cudaMemset(d.q_next_len, 0, sizeof(int)), "zero q_next_len");
        ck(cudaMemset(d.d_cap_exhausted, 0, sizeof(uint64_t)), "zero d_cap_exhausted");
        launch_init_field(d, cfg.seed);
        ck(cudaDeviceSynchronize(), "init sync");
    }

    ~ContinuumF() {
        cudaFree(d.s); cudaFree(d.L); cudaFree(d.R_mat);
        cudaFree(d.b); cudaFree(d.center); cudaFree(d.h);
        cudaFree(d.omega_dir); cudaFree(d.lens_q); cudaFree(d.lens_w);
        cudaFree(d.gate_w); cudaFree(d.twin_idx);
        cudaFree(d.anc_x); cudaFree(d.anc_y); cudaFree(d.anc_count);
        cudaFree(d.kappa); cudaFree(d.rho); cudaFree(d.doubt);
        cudaFree(d.trace_err); cudaFree(d.tension); cudaFree(d.sig);
        cudaFree(d.role); cudaFree(d.grounded);
        cudaFree(d.rel_src); cudaFree(d.rel_dst); cudaFree(d.nbrs);
        cudaFree(d.s_next); cudaFree(d.L_next); cudaFree(d.R_next);
        cudaFree(d.lens_q_next); cudaFree(d.lens_w_next);
        cudaFree(d.kappa_next); cudaFree(d.doubt_next); cudaFree(d.tension_next);
        cudaFree(d.nbr4_next); cudaFree(d.nbr9_next);
        cudaFree(d.spawn_src); cudaFree(d.spawn_dst); cudaFree(d.spawn_claimed);
        cudaFree(d.dirty);
        cudaFree(d.q_curr); cudaFree(d.q_next);
        cudaFree(d.q_curr_len); cudaFree(d.q_next_len);
        cudaFree(d.in_curr_q); cudaFree(d.in_next_q);
        cudaFree(d.d_obs_x); cudaFree(d.d_obs_y); cudaFree(d.d_rng);
        cudaFree(d.d_cap_exhausted);
    }

    // Feed one raw world observation (x_t, y_t).
    // Losslessly appends updated unit + neighbors into q_curr via deduplicated in_curr_q bitmap!
    void observe(const float* x, const float* y) {
        ck(cudaMemcpy(d.d_obs_x, x, D * sizeof(float), cudaMemcpyHostToDevice), "h2d x");
        ck(cudaMemcpy(d.d_obs_y, y, D * sizeof(float), cudaMemcpyHostToDevice), "h2d y");
        launch_sensory_step(d, cfg);
        total_obs++;
    }

    // Execute one strictly 2-phase barrier-separated endogenous round.
    // Returns active units processed (0 == genuine empty q_curr, zero eligible work).
    int step_endogenous() {
        int qlen = 0;
        ck(cudaMemcpy(&qlen, d.q_curr_len, sizeof(int), cudaMemcpyDeviceToHost), "d2h q_curr_len");
        if (qlen <= 0) return 0;
        if (qlen > d.K) qlen = d.K;

        // Invariant: q_next_len == 0 and in_next_q == all zeros on entry.
        // Phase 1: read committed buffers, write *_next / spawn_* staging buffers + enqueue into q_next.
        launch_endo_phase1(d, cfg, qlen);
        int next_len = 0;
        ck(cudaMemcpy(&next_len, d.q_next_len, sizeof(int), cudaMemcpyDeviceToHost), "d2h q_next_len");
        if (next_len > d.K) next_len = d.K;

        // Phase 2 (after Phase-1 barrier): commit dirty existing units (and clear in_curr_q) + publish spawns!
        launch_endo_phase2(d, qlen, next_len);

        // O(1) pointer swap: q_next becomes q_curr (with exact in_curr_q bitmap!),
        // old q_curr becomes empty q_next (with all-zero in_next_q bitmap!)
        std::swap(d.q_curr, d.q_next);
        std::swap(d.in_curr_q, d.in_next_q);
        std::swap(d.q_curr_len, d.q_next_len);
        ck(cudaMemset(d.q_next_len, 0, sizeof(int)), "zero q_next_len");

        total_endo_rounds++;
        total_endo_active_updates += (uint64_t)qlen;
        return qlen;
    }

    // Passive external physical-time awareness (<= 1 Hz). NEVER modifies event queues!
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
        h.cfg = cfg;
        h.K = K;
        auto pull = [](auto& vec, const auto* dev, size_t n) {
            vec.resize(n);
            if (n > 0) ck(cudaMemcpy(vec.data(), dev, n * sizeof(vec[0]), cudaMemcpyDeviceToHost), "d2h snap");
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
        pull(h.in_curr_q, d.in_curr_q, K);
        pull(h.role, d.role, K);
        pull(h.grounded, d.grounded, K);
        pull(h.rng, d.d_rng, K);

        ck(cudaMemcpy(&h.q_curr_len, d.q_curr_len, sizeof(int), cudaMemcpyDeviceToHost), "d2h qlen");
        if (h.q_curr_len < 0) h.q_curr_len = 0;
        if (h.q_curr_len > K) h.q_curr_len = K;
        pull(h.q_curr_prefix, d.q_curr, (size_t)h.q_curr_len);
        ck(cudaMemcpy(&h.capacity_exhausted_events, d.d_cap_exhausted, sizeof(uint64_t), cudaMemcpyDeviceToHost), "d2h cap");

        h.elapsed_physical_sec = elapsed_physical_sec;
        h.total_obs = total_obs;
        h.total_endo_rounds = total_endo_rounds;
        h.total_endo_active_updates = total_endo_active_updates;
        return h;
    }

    // Hardened full-state binary checkpoint save ("CF01" v2):
    // Persists MediumConfig + all consequential state + exact q_curr_prefix; checks flush/close/rename!
    bool save_checkpoint(const std::string& path) const {
        HostSnapshot h = snapshot_ro();
        std::string tmp = path + ".tmp";
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        if (!f) return false;
        auto wr = [&](const void* p, size_t bytes) {
            if (bytes > 0) f.write(reinterpret_cast<const char*>(p), bytes);
        };
        auto wrv = [&](const auto& v) { wr(v.data(), v.size() * sizeof(v[0])); };
        uint32_t magic = CKPT_MAGIC, ver = CKPT_VERSION;
        wr(&magic, 4); wr(&ver, 4);
        wr(&h.cfg, sizeof(MediumConfig));
        wr(&h.q_curr_len, 4);
        wr(&h.elapsed_physical_sec, 8);
        wr(&h.total_obs, 8); wr(&h.total_endo_rounds, 8); wr(&h.total_endo_active_updates, 8);
        wr(&h.capacity_exhausted_events, 8);
        wrv(h.s); wrv(h.L); wrv(h.R_mat); wrv(h.b); wrv(h.center); wrv(h.h);
        wrv(h.omega_dir); wrv(h.lens_q); wrv(h.lens_w); wrv(h.gate_w);
        wrv(h.anc_x); wrv(h.anc_y); wrv(h.kappa); wrv(h.rho); wrv(h.doubt);
        wrv(h.trace_err); wrv(h.tension); wrv(h.sig);
        wrv(h.twin_idx); wrv(h.anc_count); wrv(h.rel_src); wrv(h.rel_dst);
        wrv(h.nbrs); wrv(h.role); wrv(h.grounded); wrv(h.rng);
        wrv(h.q_curr_prefix);
        f.flush();
        bool ok = f.good();
        f.close();
        if (!ok || f.fail()) {
            std::remove(tmp.c_str());
            return false;
        }
        if (std::rename(tmp.c_str(), path.c_str()) != 0) {
            std::remove(tmp.c_str());
            return false;
        }
        return true;
    }

    // Fail-closed checkpoint load ("CF01" v2):
    // Verifies magic, version, exact MediumConfig equality, q_curr_len bounds, queue uniqueness,
    // semantic role/index bounds, and exact EOF (no truncation, no trailing garbage)!
    bool load_checkpoint(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        auto rd = [&](void* p, size_t bytes) -> bool {
            if (bytes == 0) return true;
            f.read(reinterpret_cast<char*>(p), bytes);
            return (bool)f && (size_t)f.gcount() == bytes;
        };
        uint32_t magic = 0, ver = 0;
        MediumConfig cfg_in;
        int qlen_in = 0;
        double elap_in = 0.0;
        uint64_t obs_in = 0, er_in = 0, eau_in = 0, cap_in = 0;

        if (!rd(&magic, 4) || !rd(&ver, 4) || !rd(&cfg_in, sizeof(MediumConfig)) || !rd(&qlen_in, 4)) return false;
        if (magic != CKPT_MAGIC || ver != CKPT_VERSION) return false;
        if (std::memcmp(&cfg_in, &cfg, sizeof(MediumConfig)) != 0) return false; // strict config match!
        int K = d.K;
        if (qlen_in < 0 || qlen_in > K) return false;
        if (!rd(&elap_in, 8) || !rd(&obs_in, 8) || !rd(&er_in, 8) || !rd(&eau_in, 8) || !rd(&cap_in, 8)) return false;

        auto readv = [&](auto& v, size_t n) -> bool {
            v.resize(n);
            return rd(v.data(), n * sizeof(v[0]));
        };
        HostSnapshot h;
        if (!readv(h.s, K) || !readv(h.L, (size_t)K * D * R) || !readv(h.R_mat, (size_t)K * D * R) ||
            !readv(h.b, (size_t)K * D) || !readv(h.center, (size_t)K * D) || !readv(h.h, (size_t)K * D) ||
            !readv(h.omega_dir, (size_t)K * D) || !readv(h.lens_q, (size_t)K * D) || !readv(h.lens_w, K) ||
            !readv(h.gate_w, (size_t)K * D) || !readv(h.anc_x, (size_t)K * N_ANC * D) ||
            !readv(h.anc_y, (size_t)K * N_ANC * D) || !readv(h.kappa, K) || !readv(h.rho, K) ||
            !readv(h.doubt, K) || !readv(h.trace_err, K) || !readv(h.tension, K) ||
            !readv(h.sig, (size_t)K * SIG_DIM) || !readv(h.twin_idx, K) || !readv(h.anc_count, K) ||
            !readv(h.rel_src, K) || !readv(h.rel_dst, K) || !readv(h.nbrs, (size_t)K * DEG) ||
            !readv(h.role, K) || !readv(h.grounded, K) || !readv(h.rng, K) ||
            !readv(h.q_curr_prefix, (size_t)qlen_in)) return false;

        // Fail closed on trailing bytes!
        char extra = 0;
        if (f.read(&extra, 1)) return false;

        // Semantic validation before mutating device state
        for (int k = 0; k < K; ++k) {
            if (h.role[k] > ROLE_FIBER_TWIN) return false;
            if (h.grounded[k] > 1) return false;
            if (h.twin_idx[k] < -1 || h.twin_idx[k] >= K) return false;
            if (h.rel_src[k] < -1 || h.rel_src[k] >= K) return false;
            if (h.rel_dst[k] < -1 || h.rel_dst[k] >= K) return false;
        }
        std::vector<int> in_curr(K, 0);
        for (int i = 0; i < qlen_in; ++i) {
            int id = h.q_curr_prefix[i];
            if (id < 0 || id >= K || in_curr[id] != 0) return false; // reject out-of-range or duplicate!
            in_curr[id] = 1;
        }

        // All validations passed -> commit atomically to GPU!
        auto pushv = [](auto* dev, const auto& v) {
            if (!v.empty()) ck(cudaMemcpy(dev, v.data(), v.size() * sizeof(v[0]), cudaMemcpyHostToDevice), "h2d ckpt");
        };
        pushv(d.s, h.s); pushv(d.L, h.L); pushv(d.R_mat, h.R_mat);
        pushv(d.b, h.b); pushv(d.center, h.center); pushv(d.h, h.h);
        pushv(d.omega_dir, h.omega_dir); pushv(d.lens_q, h.lens_q); pushv(d.lens_w, h.lens_w);
        pushv(d.gate_w, h.gate_w); pushv(d.anc_x, h.anc_x); pushv(d.anc_y, h.anc_y);
        pushv(d.kappa, h.kappa); pushv(d.rho, h.rho); pushv(d.doubt, h.doubt);
        pushv(d.trace_err, h.trace_err); pushv(d.tension, h.tension); pushv(d.sig, h.sig);
        pushv(d.twin_idx, h.twin_idx); pushv(d.anc_count, h.anc_count);
        pushv(d.rel_src, h.rel_src); pushv(d.rel_dst, h.rel_dst); pushv(d.nbrs, h.nbrs);
        pushv(d.role, h.role); pushv(d.grounded, h.grounded); pushv(d.d_rng, h.rng);
        pushv(d.in_curr_q, in_curr);
        ck(cudaMemset(d.q_curr, 0, K * sizeof(int)), "zero q_curr tail");
        pushv(d.q_curr, h.q_curr_prefix);
        ck(cudaMemcpy(d.q_curr_len, &qlen_in, sizeof(int), cudaMemcpyHostToDevice), "set qlen");
        ck(cudaMemcpy(d.d_cap_exhausted, &cap_in, sizeof(uint64_t), cudaMemcpyHostToDevice), "set cap");

        // Reset clean scratch/staging state
        ck(cudaMemset(d.q_next_len, 0, sizeof(int)), "zero q_next_len");
        ck(cudaMemset(d.in_next_q, 0, K * sizeof(int)), "zero in_next_q");
        ck(cudaMemset(d.spawn_claimed, 0, K * sizeof(int)), "zero spawn_claimed");
        ck(cudaMemset(d.dirty, 0, K * sizeof(uint8_t)), "zero dirty");
        ck(cudaMemcpy(d.s_next, d.s, K * sizeof(float), cudaMemcpyDeviceToDevice), "sync s_next");
        ck(cudaMemcpy(d.L_next, d.L, (size_t)K * D * R * sizeof(float), cudaMemcpyDeviceToDevice), "sync L_next");
        ck(cudaMemcpy(d.R_next, d.R_mat, (size_t)K * D * R * sizeof(float), cudaMemcpyDeviceToDevice), "sync R_next");

        elapsed_physical_sec = elap_in;
        total_obs = obs_in;
        total_endo_rounds = er_in;
        total_endo_active_updates = eau_in;
        ck(cudaDeviceSynchronize(), "load sync");
        return true;
    }
};

} // namespace cf
