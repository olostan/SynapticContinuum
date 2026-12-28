// SynapticContinuum V4 — Campaign 09 Wave 11B (x299 cuda:1, RTX 5060 Ti, sm_120)
// Batched Multi-Individual L2-Resident GPU Cohort Throughput Benchmark.
//
// Evaluates B independent living V4SF v12 individuals stepped simultaneously on GPU
// (blockIdx.x = region k in [0..K-1], blockIdx.y = individual b in [0..B-1], zero sleep_for):
//   - Each individual owns completely independent state, seeds, regions, bilinear operators
//     (v_m, u_m), commutator J, and sparse durable bank (keys, active flags).
//   - Batch sweep: B = 1, 4, 8, 16, 32, 64 at (K=64, M_dur=512, probe_k=64)
//     and (K=64, M_dur=2048, probe_k=64), 2,000 timed ticks per point (200 warmup ticks).
//   - Exact CPU<->GPU numerical parity check on B=4 independent individuals with distinct seeds
//     plus GPU-cohort vs isolated-B=1 bitwise invariance check (zero cross-individual leakage).
//
// Does not modify any v4/runtime/ files. Allocates << 1 GiB VRAM.

#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr int D = 64;
constexpr int M_OP = 8;
constexpr int PHI_DIM = 2 * M_OP;              // 16
constexpr int N_REGIMES = 3;
constexpr int N_MOD = 4;                       // [ten, lp, sat, ap]
constexpr int THETA_DIM = N_REGIMES * N_MOD;   // 12
constexpr int BLOCK_THREADS = 64;              // 2 warps == D

constexpr float TAU_J = 0.25f;
constexpr float WAKE_RES_THRESH = 0.30f;
constexpr float NOVELTY_WAKE_THRESH = 0.22f;
constexpr int WAKE_COOLDOWN_TICKS = 28;
constexpr int STRIDE_COPRIME = 19;             // odd => coprime to power-of-2 M_dur

constexpr double TICKS_PER_SIM_HOUR_10HZ = 36000.0;

#define CUDA_CHECK(call) do { \
    cudaError_t err__ = (call); \
    if (err__ != cudaSuccess) { \
        std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err__)); \
        std::exit(1); \
    } \
} while (0)

// ---------------- Host helpers ----------------
struct VecD {
    float v[D]{};
};

inline float dot_cpu(const float* a, const float* b, int n) {
    float s = 0.0f;
    for (int i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
}

inline void normalize_cpu(float* a, int n) {
    float s = dot_cpu(a, a, n);
    float inv = 1.0f / std::sqrt(std::max(s, 1e-12f));
    for (int i = 0; i < n; ++i) a[i] *= inv;
}

inline VecD rand_gauss(std::mt19937& rng, float s = 1.0f) {
    std::normal_distribution<float> nd(0.0f, s);
    VecD r;
    for (int i = 0; i < D; ++i) r.v[i] = nd(rng);
    return r;
}

inline VecD rand_unit(std::mt19937& rng) {
    VecD r = rand_gauss(rng, 1.0f);
    normalize_cpu(r.v, D);
    return r;
}

std::vector<VecD> rand_orthonormal_basis(std::mt19937& rng, int count) {
    std::vector<VecD> basis;
    basis.reserve(count);
    for (int i = 0; i < count; ++i) {
        VecD w = rand_gauss(rng, 1.0f);
        for (const auto& b : basis) {
            float d = dot_cpu(w.v, b.v, D);
            for (int t = 0; t < D; ++t) w.v[t] -= d * b.v[t];
        }
        float n = std::sqrt(std::max(0.0f, dot_cpu(w.v, w.v, D)));
        if (n < 1e-5f) { --i; continue; }
        for (int t = 0; t < D; ++t) w.v[t] /= n;
        basis.push_back(w);
    }
    return basis;
}

// ---------------- Memory accounting ----------------
struct MemoryFootprint {
    size_t per_ind_operators_bytes = 0;
    size_t per_ind_region_state_bytes = 0;
    size_t per_ind_active_bank_bytes = 0;
    size_t per_ind_full_bank_bytes = 0;
    size_t gpu_alloc_bytes = 0;          // exact bytes allocated & touched on GPU
    size_t full_working_set_bytes = 0;   // Wave-2 comparable (includes bank_vals)
};

MemoryFootprint compute_memory_footprint(int B, int K, int M_dur) {
    MemoryFootprint m;
    m.per_ind_operators_bytes = static_cast<size_t>(2 * M_OP * D + M_OP * M_OP) * sizeof(float);
    size_t per_reg =
        static_cast<size_t>(N_MOD + THETA_DIM + 1 + D + PHI_DIM + D + 1) * sizeof(float) +
        static_cast<size_t>(3) * sizeof(int) +
        static_cast<size_t>(3) * sizeof(uint8_t) +
        static_cast<size_t>(2) * sizeof(uint32_t);
    m.per_ind_region_state_bytes = static_cast<size_t>(K) * per_reg;
    m.per_ind_active_bank_bytes = static_cast<size_t>(M_dur) * (static_cast<size_t>(D) * sizeof(float) + sizeof(uint8_t));
    m.per_ind_full_bank_bytes = static_cast<size_t>(M_dur) * (static_cast<size_t>(2 * D) * sizeof(float) + sizeof(uint8_t));
    m.gpu_alloc_bytes = static_cast<size_t>(B) * (m.per_ind_operators_bytes + m.per_ind_region_state_bytes + m.per_ind_active_bank_bytes);
    m.full_working_set_bytes = static_cast<size_t>(B) * (m.per_ind_operators_bytes + m.per_ind_region_state_bytes + m.per_ind_full_bank_bytes);
    return m;
}

// ---------------- Host single-individual state ----------------
struct V12State {
    int K = 0;
    int M_dur = 0;
    uint32_t seed = 0;
    std::vector<float> op_v;              // [M_OP * D]
    std::vector<float> op_u;              // [M_OP * D]
    std::vector<float> op_J;              // [M_OP * M_OP]

    std::vector<float> reg_M;             // [K * 4]
    std::vector<float> reg_theta;         // [K * 12]
    std::vector<float> reg_lp_base;       // [K]
    std::vector<float> reg_proto;         // [K * D]
    std::vector<float> reg_phi;           // [K * PHI_DIM]
    std::vector<float> reg_cand2;         // [K * D]
    std::vector<float> reg_best_cos;      // [K]
    std::vector<int>   reg_wake_target;   // [K]
    std::vector<uint8_t> reg_rest_in;     // [K]
    std::vector<uint8_t> reg_rest_out;    // [K]
    std::vector<uint32_t> reg_wake_in;    // [K]
    std::vector<uint32_t> reg_wake_out;   // [K]
    std::vector<int>   asm_wake_cooldown;     // [K]
    std::vector<int>   asm_wake_cooldown_out; // [K]
    std::vector<uint8_t> reg_has_struct;  // [K]

    std::vector<float> bank_keys;         // [M_dur * D]
    std::vector<uint8_t> bank_active;     // [M_dur]
};

V12State init_state(int K, int M_dur, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> ur(0.0f, 1.0f);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    V12State st;
    st.K = K;
    st.M_dur = M_dur;
    st.seed = seed;

    auto bv = rand_orthonormal_basis(rng, M_OP);
    auto bu_raw = rand_orthonormal_basis(rng, M_OP);
    st.op_v.assign(M_OP * D, 0.0f);
    st.op_u.assign(M_OP * D, 0.0f);
    st.op_J.assign(M_OP * M_OP, 0.0f);

    for (int m = 0; m < M_OP; ++m) {
        std::copy(bv[m].v, bv[m].v + D, st.op_v.data() + m * D);
        VecD um = bu_raw[m];
        int nxt = (m + 1) % M_OP;
        for (int d = 0; d < D; ++d) um.v[d] += 0.65f * bv[nxt].v[d];
        normalize_cpu(um.v, D);
        std::copy(um.v, um.v + D, st.op_u.data() + m * D);
    }
    for (int m = 0; m < M_OP; ++m) {
        for (int n = 0; n < M_OP; ++n) {
            st.op_J[m * M_OP + n] = dot_cpu(st.op_v.data() + n * D, st.op_u.data() + m * D, D);
        }
    }

    st.reg_M.assign(K * N_MOD, 0.0f);
    st.reg_theta.assign(K * THETA_DIM, 0.0f);
    st.reg_lp_base.assign(K, 0.08f);
    st.reg_proto.assign(K * D, 0.0f);
    st.reg_phi.assign(K * PHI_DIM, 0.0f);
    st.reg_cand2.assign(K * D, 0.0f);
    st.reg_best_cos.assign(K, 0.0f);
    st.reg_wake_target.assign(K, -1);
    st.reg_rest_in.assign(K, 0u);
    st.reg_rest_out.assign(K, 0u);
    st.reg_wake_in.assign(K, 0u);
    st.reg_wake_out.assign(K, 0u);
    st.asm_wake_cooldown.assign(K, 0);
    st.asm_wake_cooldown_out.assign(K, 0);
    st.reg_has_struct.assign(K, 1u);

    const float base_theta[THETA_DIM] = {
         1.15f,  0.75f, -0.90f, -0.35f,
         0.55f,  0.35f, -0.45f,  0.55f,
         0.35f,  0.20f,  0.40f,  0.80f
    };

    for (int k = 0; k < K; ++k) {
        st.reg_M[k * N_MOD + 0] = 0.50f;
        st.reg_M[k * N_MOD + 1] = 0.30f;
        st.reg_M[k * N_MOD + 2] = 0.12f + 0.62f * ur(rng);
        st.reg_M[k * N_MOD + 3] = 0.40f;
        for (int i = 0; i < THETA_DIM; ++i) {
            st.reg_theta[k * THETA_DIM + i] = base_theta[i] + 0.08f * nd(rng);
        }
        int m_anchor = k % M_OP;
        VecD p = rand_gauss(rng, 0.18f);
        for (int d = 0; d < D; ++d) {
            p.v[d] += 0.85f * st.op_v[m_anchor * D + d] + 0.40f * st.op_u[(m_anchor + M_OP - 1) % M_OP * D + d];
        }
        normalize_cpu(p.v, D);
        std::copy(p.v, p.v + D, st.reg_proto.data() + k * D);
        st.reg_has_struct[k] = (k % 8 == 7) ? 0u : 1u;
        st.reg_rest_in[k] = (ur(rng) < 0.35f) ? 1u : 0u;
    }

    st.bank_keys.assign(static_cast<size_t>(M_dur) * D, 0.0f);
    st.bank_active.assign(M_dur, 1u);
    for (int s = 0; s < M_dur; ++s) {
        VecD kv = rand_unit(rng);
        if (s < M_dur / 4) {
            int m = s % M_OP;
            for (int d = 0; d < D; ++d) kv.v[d] = 0.70f * st.op_v[m * D + d] + 0.30f * kv.v[d];
            normalize_cpu(kv.v, D);
        }
        std::copy(kv.v, kv.v + D, st.bank_keys.data() + static_cast<size_t>(s) * D);
    }

    return st;
}

// ---------------- CPU Reference Tick (identical to Wave 2) ----------------
void cpu_tick_v12(V12State& st, uint64_t tick, int probe_k) {
    const int K = st.K;
    const int M = st.M_dur;
    const bool use_bounded = (probe_k > 0 && probe_k < M);
    const int n_probe = use_bounded ? probe_k : M;
    std::fill(st.reg_wake_out.begin(), st.reg_wake_out.end(), 0u);

    for (int k = 0; k < K; ++k) {
        float* mk = st.reg_M.data() + k * N_MOD;
        float* th = st.reg_theta.data() + k * THETA_DIM;
        const float* proto = st.reg_proto.data() + k * D;
        float* phi = st.reg_phi.data() + k * PHI_DIM;
        float* cand2 = st.reg_cand2.data() + k * D;

        int cd = st.asm_wake_cooldown[k];
        if (cd > 0) --cd;

        uint8_t has_s = st.reg_has_struct[k];
        bool resting = (st.reg_rest_in[k] != 0u);
        uint32_t woken = st.reg_wake_in[k];

        if (resting && has_s && woken != 0u && cd == 0) {
            resting = false;
            mk[2] = 0.18f;
            mk[0] = std::min(1.0f, mk[0] + 0.15f);
            cd = WAKE_COOLDOWN_TICKS;
        }
        st.asm_wake_cooldown_out[k] = cd;

        bool should_rest = (!has_s) || (resting ? (mk[2] > 0.22f) : (mk[2] >= 0.78f));
        if (should_rest) {
            st.reg_rest_out[k] = 1u;
            mk[2] = std::max(0.0f, mk[2] - 0.028f);
            if (has_s) {
                mk[0] = std::min(1.0f, mk[0] + 0.014f);
                mk[3] = std::min(1.0f, mk[3] + 0.014f);
            }
            st.reg_best_cos[k] = 0.0f;
            st.reg_wake_target[k] = -1;
            continue;
        }

        st.reg_rest_out[k] = 0u;
        mk[2] = std::min(1.0f, mk[2] + 0.024f);

        float lg[N_REGIMES], ml = -1e9f;
        for (int r = 0; r < N_REGIMES; ++r) {
            lg[r] = th[r * 4 + 0] * mk[0] + th[r * 4 + 1] * mk[1] +
                    th[r * 4 + 2] * mk[2] + th[r * 4 + 3] * mk[3];
            if (lg[r] > ml) ml = lg[r];
        }
        float w[N_REGIMES];
        float es = 0.0f;
        for (int r = 0; r < N_REGIMES; ++r) {
            w[r] = std::exp(lg[r] - ml);
            es += w[r];
        }
        float inv_es = 1.0f / (es + 1e-8f);
        for (int r = 0; r < N_REGIMES; ++r) w[r] *= inv_es;

        float u_qmc = std::fmod(0.6180339887f * static_cast<float>(tick * static_cast<uint64_t>(K) + static_cast<uint64_t>(k) + 1ULL), 1.0f);
        int chosen = (u_qmc < w[0]) ? 0 : ((u_qmc < w[0] + w[1]) ? 1 : 2);

        for (int m = 0; m < M_OP; ++m) {
            phi[m]        = dot_cpu(st.op_v.data() + m * D, proto, D);
            phi[M_OP + m] = dot_cpu(st.op_u.data() + m * D, proto, D);
        }

        int m1 = 0;
        float best_v = -1.0f;
        for (int m = 0; m < M_OP; ++m) {
            float av = std::fabs(phi[m]);
            if (av > best_v) { best_v = av; m1 = m; }
        }
        float c1 = phi[m1];
        float h1[D];
        for (int d = 0; d < D; ++d) h1[d] = proto[d] + c1 * st.op_u[m1 * D + d];
        normalize_cpu(h1, D);

        int m2 = (m1 + 1) % M_OP;
        float best_j = -1.0f;
        for (int n = 0; n < M_OP; ++n) {
            if (n == m1) continue;
            float aj = std::fabs(st.op_J[m1 * M_OP + n]);
            if (aj > best_j) { best_j = aj; m2 = n; }
        }
        float c2 = (best_j > TAU_J) ? dot_cpu(st.op_v.data() + m2 * D, h1, D) : 0.0f;
        for (int d = 0; d < D; ++d) cand2[d] = h1[d] + c2 * st.op_u[m2 * D + d];
        normalize_cpu(cand2, D);

        float best_cos = -2.0f;
        int start_idx = use_bounded
            ? static_cast<int>((tick * 17ULL + static_cast<uint64_t>(k) * 31ULL) & static_cast<uint64_t>(M - 1))
            : 0;
        for (int p = 0; p < n_probe; ++p) {
            int s = use_bounded ? ((start_idx + p * STRIDE_COPRIME) & (M - 1)) : p;
            if (!st.bank_active[s]) continue;
            float c = dot_cpu(st.bank_keys.data() + static_cast<size_t>(s) * D, cand2, D);
            if (c > best_cos) best_cos = c;
        }
        st.reg_best_cos[k] = best_cos;
        float nov = 1.0f - std::clamp(best_cos, -1.0f, 1.0f);

        int best_j_reg = -1;
        if (nov > NOVELTY_WAKE_THRESH && best_j > TAU_J) {
            float best_res = WAKE_RES_THRESH;
            const float* eff = st.op_u.data() + m2 * D;
            for (int j = 0; j < K; ++j) {
                if (j == k || !st.reg_has_struct[j] || st.reg_rest_in[j] == 0u || st.asm_wake_cooldown[j] > 0) continue;
                float res = dot_cpu(eff, st.reg_proto.data() + j * D, D);
                if (res > best_res) {
                    best_res = res;
                    best_j_reg = j;
                }
            }
            if (best_j_reg >= 0) {
                st.reg_wake_out[best_j_reg] |= 1u;
            }
        }
        st.reg_wake_target[k] = best_j_reg;

        float lp_gain = 0.65f * nov;
        float adv = lp_gain - st.reg_lp_base[k];
        st.reg_lp_base[k] = 0.92f * st.reg_lp_base[k] + 0.08f * lp_gain;
        mk[1] = std::min(1.0f, 0.92f * mk[1] + 0.30f * nov);
        for (int r = 0; r < N_REGIMES; ++r) {
            float grad = ((r == chosen) ? 1.0f : 0.0f) - w[r];
            for (int c = 0; c < N_MOD; ++c) {
                th[r * 4 + c] = std::clamp(th[r * 4 + c] + 0.24f * adv * grad * mk[c], -3.0f, 3.0f);
            }
        }
    }

    std::swap(st.reg_rest_in, st.reg_rest_out);
    std::swap(st.reg_wake_in, st.reg_wake_out);
    std::swap(st.asm_wake_cooldown, st.asm_wake_cooldown_out);
}

// ---------------- Warp-shuffle reduction helpers ----------------
__device__ __forceinline__ float block_reduce_sum_64(float val, float* s_warp2) {
    unsigned mask = 0xffffffffu;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        val += __shfl_down_sync(mask, val, off);
    }
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) s_warp2[warp] = val;
    __syncthreads();
    if (threadIdx.x == 0) {
        s_warp2[0] = s_warp2[0] + s_warp2[1];
    }
    __syncthreads();
    return s_warp2[0];
}

__device__ __forceinline__ float block_reduce_max_64(float val, float* s_warp2) {
    unsigned mask = 0xffffffffu;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float other = __shfl_down_sync(mask, val, off);
        if (other > val) val = other;
    }
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) s_warp2[warp] = val;
    __syncthreads();
    if (threadIdx.x == 0) {
        s_warp2[0] = fmaxf(s_warp2[0], s_warp2[1]);
    }
    __syncthreads();
    return s_warp2[0];
}

// ---------------- Batched Multi-Individual Fused GPU Kernel ----------------
// Grid:  (K, B) -> blockIdx.x = region k, blockIdx.y = individual_id b
// Block: (64)   -> tid in [0..D-1]
__global__ void fused_v12_cohort_kernel(
    const float* __restrict__ op_v_all,         // [B * M_OP * D]
    const float* __restrict__ op_u_all,         // [B * M_OP * D]
    const float* __restrict__ op_J_all,         // [B * M_OP * M_OP]
    float* __restrict__ reg_M_all,              // [B * K * N_MOD]
    float* __restrict__ reg_theta_all,          // [B * K * THETA_DIM]
    float* __restrict__ reg_lp_base_all,        // [B * K]
    const float* __restrict__ reg_proto_all,    // [B * K * D]
    float* __restrict__ reg_phi_all,            // [B * K * PHI_DIM]
    float* __restrict__ reg_cand2_all,          // [B * K * D]
    float* __restrict__ reg_best_cos_all,       // [B * K]
    int* __restrict__ reg_wake_target_all,      // [B * K]
    const uint8_t* __restrict__ reg_rest_in_all,   // [B * K]
    uint8_t* __restrict__ reg_rest_out_all,        // [B * K]
    const uint32_t* __restrict__ reg_wake_in_all,  // [B * K]
    uint32_t* __restrict__ reg_wake_out_all,       // [B * K]
    const int* __restrict__ asm_cooldown_in_all,   // [B * K]
    int* __restrict__ asm_cooldown_out_all,        // [B * K]
    const uint8_t* __restrict__ reg_has_struct_all,// [B * K]
    const float* __restrict__ bank_keys_all,       // [B * M_dur * D]
    const uint8_t* __restrict__ bank_active_all,   // [B * M_dur]
    int K, int B, int M_dur, int probe_k, uint64_t tick)
{
    const int k = static_cast<int>(blockIdx.x);
    const int b = static_cast<int>(blockIdx.y);
    if (k >= K || b >= B) return;
    const int tid = static_cast<int>(threadIdx.x);

    // Slice pointers strictly isolated to individual b
    const float* op_v = op_v_all + static_cast<size_t>(b) * (M_OP * D);
    const float* op_u = op_u_all + static_cast<size_t>(b) * (M_OP * D);
    const float* op_J = op_J_all + static_cast<size_t>(b) * (M_OP * M_OP);

    const size_t reg_base = static_cast<size_t>(b) * static_cast<size_t>(K);
    float* reg_M = reg_M_all + reg_base * N_MOD;
    float* reg_theta = reg_theta_all + reg_base * THETA_DIM;
    float* reg_lp_base = reg_lp_base_all + reg_base;
    const float* reg_proto = reg_proto_all + reg_base * D;
    float* reg_phi = reg_phi_all + reg_base * PHI_DIM;
    float* reg_cand2 = reg_cand2_all + reg_base * D;
    float* reg_best_cos = reg_best_cos_all + reg_base;
    int* reg_wake_target = reg_wake_target_all + reg_base;
    const uint8_t* reg_rest_in = reg_rest_in_all + reg_base;
    uint8_t* reg_rest_out = reg_rest_out_all + reg_base;
    const uint32_t* reg_wake_in = reg_wake_in_all + reg_base;
    uint32_t* reg_wake_out = reg_wake_out_all + reg_base;
    const int* asm_cooldown_in = asm_cooldown_in_all + reg_base;
    int* asm_cooldown_out = asm_cooldown_out_all + reg_base;
    const uint8_t* reg_has_struct = reg_has_struct_all + reg_base;

    const size_t bank_base = static_cast<size_t>(b) * static_cast<size_t>(M_dur);
    const float* bank_keys = bank_keys_all + bank_base * D;
    const uint8_t* bank_active = bank_active_all + bank_base;

    __shared__ float s_warp2[2];
    __shared__ float s_red_val[2];
    __shared__ int   s_red_idx[2];
    __shared__ float s_proto[D];
    __shared__ float s_cand2[D];
    __shared__ float s_eff[D];
    __shared__ float s_phi[PHI_DIM];
    __shared__ float s_mk[N_MOD];
    __shared__ float s_w[N_REGIMES];
    __shared__ int   s_resting;
    __shared__ int   s_chosen;
    __shared__ int   s_m1, s_m2;
    __shared__ float s_best_j;

    // Step A: Async local FHN rest/wake + refractory cooldown
    if (tid == 0) {
        float* mk = reg_M + k * N_MOD;
        float m0 = mk[0], m1 = mk[1], m2 = mk[2], m3 = mk[3];
        int cd = asm_cooldown_in[k];
        if (cd > 0) --cd;

        uint8_t has_s = reg_has_struct[k];
        bool resting = (reg_rest_in[k] != 0u);
        uint32_t woken = reg_wake_in[k];

        if (resting && has_s && woken != 0u && cd == 0) {
            resting = false;
            m2 = 0.18f;
            m0 = fminf(1.0f, m0 + 0.15f);
            cd = WAKE_COOLDOWN_TICKS;
        }
        asm_cooldown_out[k] = cd;

        bool should_rest = (!has_s) || (resting ? (m2 > 0.22f) : (m2 >= 0.78f));
        if (should_rest) {
            reg_rest_out[k] = 1u;
            m2 = fmaxf(0.0f, m2 - 0.028f);
            if (has_s) {
                m0 = fminf(1.0f, m0 + 0.014f);
                m3 = fminf(1.0f, m3 + 0.014f);
            }
            mk[0] = m0; mk[1] = m1; mk[2] = m2; mk[3] = m3;
            reg_best_cos[k] = 0.0f;
            reg_wake_target[k] = -1;
            s_resting = 1;
        } else {
            reg_rest_out[k] = 0u;
            m2 = fminf(1.0f, m2 + 0.024f);
            mk[0] = m0; mk[1] = m1; mk[2] = m2; mk[3] = m3;
            s_mk[0] = m0; s_mk[1] = m1; s_mk[2] = m2; s_mk[3] = m3;

            // Step B: Softmax over per-region asm_theta_reg[b][k][3x4] + QMC draw
            const float* th = reg_theta + k * THETA_DIM;
            float lg0 = th[0]*m0 + th[1]*m1 + th[2]*m2 + th[3]*m3;
            float lg1 = th[4]*m0 + th[5]*m1 + th[6]*m2 + th[7]*m3;
            float lg2 = th[8]*m0 + th[9]*m1 + th[10]*m2 + th[11]*m3;
            float ml = fmaxf(lg0, fmaxf(lg1, lg2));
            float w0 = expf(lg0 - ml);
            float w1 = expf(lg1 - ml);
            float w2 = expf(lg2 - ml);
            float inv = 1.0f / (w0 + w1 + w2 + 1e-8f);
            w0 *= inv; w1 *= inv; w2 *= inv;
            s_w[0] = w0; s_w[1] = w1; s_w[2] = w2;

            float u_qmc = fmodf(0.6180339887f * static_cast<float>(tick * static_cast<uint64_t>(K) + static_cast<uint64_t>(k) + 1ULL), 1.0f);
            s_chosen = (u_qmc < w0) ? 0 : ((u_qmc < w0 + w1) ? 1 : 2);
            s_resting = 0;
        }
    }
    __syncthreads();
    if (s_resting) return;

    float p_val = reg_proto[k * D + tid];
    s_proto[tid] = p_val;
    __syncthreads();

    // Step C: Phi(x) in R^16 projection
    for (int m = 0; m < M_OP; ++m) {
        float dv = block_reduce_sum_64(op_v[m * D + tid] * p_val, s_warp2);
        if (tid == 0) {
            s_phi[m] = dv;
            reg_phi[k * PHI_DIM + m] = dv;
        }
        float du = block_reduce_sum_64(op_u[m * D + tid] * p_val, s_warp2);
        if (tid == 0) {
            s_phi[M_OP + m] = du;
            reg_phi[k * PHI_DIM + M_OP + m] = du;
        }
    }

    // Step D: Bilinear operator + 8x8 commutator J 2-hop candidate generation
    if (tid == 0) {
        int m1 = 0;
        float best_v = -1.0f;
        for (int m = 0; m < M_OP; ++m) {
            float av = fabsf(s_phi[m]);
            if (av > best_v) { best_v = av; m1 = m; }
        }
        s_m1 = m1;

        int m2 = (m1 + 1) % M_OP;
        float best_j = -1.0f;
        for (int n = 0; n < M_OP; ++n) {
            if (n == m1) continue;
            float aj = fabsf(op_J[m1 * M_OP + n]);
            if (aj > best_j) { best_j = aj; m2 = n; }
        }
        s_m2 = m2;
        s_best_j = best_j;
    }
    __syncthreads();

    float h1_val = s_proto[tid] + s_phi[s_m1] * op_u[s_m1 * D + tid];
    float h1_n2 = block_reduce_sum_64(h1_val * h1_val, s_warp2);
    h1_val *= 1.0f / sqrtf(fmaxf(h1_n2, 1e-12f));

    float eff_val = op_u[s_m2 * D + tid];
    s_eff[tid] = eff_val;

    float c2 = 0.0f;
    if (s_best_j > TAU_J) {
        c2 = block_reduce_sum_64(op_v[s_m2 * D + tid] * h1_val, s_warp2);
    }
    float c2_val = h1_val + c2 * eff_val;
    float c2_n2 = block_reduce_sum_64(c2_val * c2_val, s_warp2);
    c2_val *= 1.0f / sqrtf(fmaxf(c2_n2, 1e-12f));
    s_cand2[tid] = c2_val;
    reg_cand2[k * D + tid] = c2_val;
    __syncthreads();

    // Step E: Sparse durable-bank novelty check (bounded-budget probe_k or full scan)
    const bool use_bounded = (probe_k > 0 && probe_k < M_dur);
    const int n_probe = use_bounded ? probe_k : M_dur;
    const int start_idx = use_bounded
        ? static_cast<int>((tick * 17ULL + static_cast<uint64_t>(k) * 31ULL) & static_cast<uint64_t>(M_dur - 1))
        : 0;

    float local_best = -2.0f;
    for (int p = tid; p < n_probe; p += BLOCK_THREADS) {
        int s = use_bounded ? ((start_idx + p * STRIDE_COPRIME) & (M_dur - 1)) : p;
        if (!bank_active[s]) continue;
        const float* kp = bank_keys + static_cast<size_t>(s) * D;
        float c = 0.0f;
        #pragma unroll 8
        for (int d = 0; d < D; ++d) {
            c += kp[d] * s_cand2[d];
        }
        if (c > local_best) local_best = c;
    }
    float best_cos = block_reduce_max_64(local_best, s_warp2);
    if (tid == 0) {
        reg_best_cos[k] = best_cos;
    }

    // Step F: Cross-region wake pulse routing (strictly within individual b)
    float nov = 1.0f - fminf(1.0f, fmaxf(-1.0f, best_cos));
    int best_j_reg = -1;
    if (nov > NOVELTY_WAKE_THRESH && s_best_j > TAU_J) {
        float l_res = WAKE_RES_THRESH;
        int l_idx = -1;
        for (int j = tid; j < K; j += BLOCK_THREADS) {
            if (j == k || !reg_has_struct[j] || reg_rest_in[j] == 0u || asm_cooldown_in[j] > 0) continue;
            const float* pj = reg_proto + j * D;
            float res = 0.0f;
            #pragma unroll 8
            for (int d = 0; d < D; ++d) res += s_eff[d] * pj[d];
            if (res > l_res) {
                l_res = res;
                l_idx = j;
            }
        }
        unsigned mask = 0xffffffffu;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float o_res = __shfl_down_sync(mask, l_res, off);
            int o_idx = __shfl_down_sync(mask, l_idx, off);
            if (o_idx >= 0 && (l_idx < 0 || o_res > l_res || (o_res == l_res && o_idx < l_idx))) {
                l_res = o_res;
                l_idx = o_idx;
            }
        }
        int lane = tid & 31;
        int warp = tid >> 5;
        if (lane == 0) {
            s_red_val[warp] = l_res;
            s_red_idx[warp] = l_idx;
        }
        __syncthreads();
        if (tid == 0) {
            float r0 = s_red_val[0], r1 = s_red_val[1];
            int i0 = s_red_idx[0], i1 = s_red_idx[1];
            if (i1 >= 0 && (i0 < 0 || r1 > r0 || (r1 == r0 && i1 < i0))) {
                best_j_reg = i1;
            } else {
                best_j_reg = i0;
            }
            if (best_j_reg >= 0) {
                atomicOr(&reg_wake_out[best_j_reg], 1u);
            }
            reg_wake_target[k] = best_j_reg;
        }
    } else if (tid == 0) {
        reg_wake_target[k] = -1;
    }

    // Step G: Per-region asm_theta_reg[b][k] policy-gradient update
    if (tid == 0) {
        float lp_gain = 0.65f * nov;
        float lp_b = reg_lp_base[k];
        float adv = lp_gain - lp_b;
        reg_lp_base[k] = 0.92f * lp_b + 0.08f * lp_gain;

        float m0 = s_mk[0];
        float m1 = fminf(1.0f, 0.92f * s_mk[1] + 0.30f * nov);
        float m2 = s_mk[2];
        float m3 = s_mk[3];
        reg_M[k * N_MOD + 1] = m1;

        float* th = reg_theta + k * THETA_DIM;
        int chosen = s_chosen;
        for (int r = 0; r < N_REGIMES; ++r) {
            float grad = ((r == chosen) ? 1.0f : 0.0f) - s_w[r];
            float g_adv = 0.24f * adv * grad;
            th[r * 4 + 0] = fminf(3.0f, fmaxf(-3.0f, th[r * 4 + 0] + g_adv * m0));
            th[r * 4 + 1] = fminf(3.0f, fmaxf(-3.0f, th[r * 4 + 1] + g_adv * m1));
            th[r * 4 + 2] = fminf(3.0f, fmaxf(-3.0f, th[r * 4 + 2] + g_adv * m2));
            th[r * 4 + 3] = fminf(3.0f, fmaxf(-3.0f, th[r * 4 + 3] + g_adv * m3));
        }
    }
}

// ---------------- Batched GPU Cohort Context ----------------
struct CohortGpuContext {
    int B = 0;
    int K = 0;
    int M_dur = 0;
    float *d_op_v = nullptr, *d_op_u = nullptr, *d_op_J = nullptr;
    float *d_reg_M = nullptr, *d_reg_theta = nullptr, *d_reg_lp_base = nullptr;
    float *d_reg_proto = nullptr, *d_reg_phi = nullptr, *d_reg_cand2 = nullptr;
    float *d_reg_best_cos = nullptr;
    int *d_reg_wake_target = nullptr;
    uint8_t *d_reg_rest_in = nullptr, *d_reg_rest_out = nullptr;
    uint32_t *d_reg_wake_in = nullptr, *d_reg_wake_out = nullptr;
    int *d_cooldown_in = nullptr, *d_cooldown_out = nullptr;
    uint8_t *d_has_struct = nullptr;
    float *d_bank_keys = nullptr;
    uint8_t *d_bank_active = nullptr;

    void allocate_and_upload(const std::vector<V12State>& cohort) {
        B = static_cast<int>(cohort.size());
        K = cohort[0].K;
        M_dur = cohort[0].M_dur;

        const size_t sz_v = static_cast<size_t>(M_OP * D);
        const size_t sz_u = static_cast<size_t>(M_OP * D);
        const size_t sz_J = static_cast<size_t>(M_OP * M_OP);
        const size_t sz_M = static_cast<size_t>(K * N_MOD);
        const size_t sz_th = static_cast<size_t>(K * THETA_DIM);
        const size_t sz_K = static_cast<size_t>(K);
        const size_t sz_proto = static_cast<size_t>(K * D);
        const size_t sz_phi = static_cast<size_t>(K * PHI_DIM);
        const size_t sz_keys = static_cast<size_t>(M_dur) * D;
        const size_t sz_act = static_cast<size_t>(M_dur);

        CUDA_CHECK(cudaMalloc(&d_op_v, static_cast<size_t>(B) * sz_v * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_op_u, static_cast<size_t>(B) * sz_u * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_op_J, static_cast<size_t>(B) * sz_J * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_reg_M, static_cast<size_t>(B) * sz_M * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_reg_theta, static_cast<size_t>(B) * sz_th * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_reg_lp_base, static_cast<size_t>(B) * sz_K * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_reg_proto, static_cast<size_t>(B) * sz_proto * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_reg_phi, static_cast<size_t>(B) * sz_phi * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_reg_cand2, static_cast<size_t>(B) * sz_proto * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_reg_best_cos, static_cast<size_t>(B) * sz_K * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_reg_wake_target, static_cast<size_t>(B) * sz_K * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_reg_rest_in, static_cast<size_t>(B) * sz_K * sizeof(uint8_t)));
        CUDA_CHECK(cudaMalloc(&d_reg_rest_out, static_cast<size_t>(B) * sz_K * sizeof(uint8_t)));
        CUDA_CHECK(cudaMalloc(&d_reg_wake_in, static_cast<size_t>(B) * sz_K * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_reg_wake_out, static_cast<size_t>(B) * sz_K * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_cooldown_in, static_cast<size_t>(B) * sz_K * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_cooldown_out, static_cast<size_t>(B) * sz_K * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_has_struct, static_cast<size_t>(B) * sz_K * sizeof(uint8_t)));
        CUDA_CHECK(cudaMalloc(&d_bank_keys, static_cast<size_t>(B) * sz_keys * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_bank_active, static_cast<size_t>(B) * sz_act * sizeof(uint8_t)));

        for (int b = 0; b < B; ++b) {
            const auto& st = cohort[b];
            CUDA_CHECK(cudaMemcpy(d_op_v + b * sz_v, st.op_v.data(), sz_v * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_op_u + b * sz_u, st.op_u.data(), sz_u * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_op_J + b * sz_J, st.op_J.data(), sz_J * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_reg_M + b * sz_M, st.reg_M.data(), sz_M * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_reg_theta + b * sz_th, st.reg_theta.data(), sz_th * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_reg_lp_base + b * sz_K, st.reg_lp_base.data(), sz_K * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_reg_proto + b * sz_proto, st.reg_proto.data(), sz_proto * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_reg_phi + b * sz_phi, st.reg_phi.data(), sz_phi * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_reg_cand2 + b * sz_proto, st.reg_cand2.data(), sz_proto * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_reg_best_cos + b * sz_K, st.reg_best_cos.data(), sz_K * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_reg_wake_target + b * sz_K, st.reg_wake_target.data(), sz_K * sizeof(int), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_reg_rest_in + b * sz_K, st.reg_rest_in.data(), sz_K * sizeof(uint8_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_reg_rest_out + b * sz_K, st.reg_rest_out.data(), sz_K * sizeof(uint8_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_reg_wake_in + b * sz_K, st.reg_wake_in.data(), sz_K * sizeof(uint32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_reg_wake_out + b * sz_K, st.reg_wake_out.data(), sz_K * sizeof(uint32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_cooldown_in + b * sz_K, st.asm_wake_cooldown.data(), sz_K * sizeof(int), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_cooldown_out + b * sz_K, st.asm_wake_cooldown_out.data(), sz_K * sizeof(int), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_has_struct + b * sz_K, st.reg_has_struct.data(), sz_K * sizeof(uint8_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_bank_keys + b * sz_keys, st.bank_keys.data(), sz_keys * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_bank_active + b * sz_act, st.bank_active.data(), sz_act * sizeof(uint8_t), cudaMemcpyHostToDevice));
        }
    }

    void step(uint64_t tick, int probe_k) {
        CUDA_CHECK(cudaMemsetAsync(d_reg_wake_out, 0, static_cast<size_t>(B) * static_cast<size_t>(K) * sizeof(uint32_t)));
        dim3 grid(static_cast<unsigned>(K), static_cast<unsigned>(B));
        dim3 block(BLOCK_THREADS);
        fused_v12_cohort_kernel<<<grid, block>>>(
            d_op_v, d_op_u, d_op_J,
            d_reg_M, d_reg_theta, d_reg_lp_base,
            d_reg_proto, d_reg_phi, d_reg_cand2,
            d_reg_best_cos, d_reg_wake_target,
            d_reg_rest_in, d_reg_rest_out,
            d_reg_wake_in, d_reg_wake_out,
            d_cooldown_in, d_cooldown_out, d_has_struct,
            d_bank_keys, d_bank_active,
            K, B, M_dur, probe_k, tick);
        std::swap(d_reg_rest_in, d_reg_rest_out);
        std::swap(d_reg_wake_in, d_reg_wake_out);
        std::swap(d_cooldown_in, d_cooldown_out);
    }

    void download(std::vector<V12State>& out) const {
        const size_t sz_M = static_cast<size_t>(K * N_MOD);
        const size_t sz_th = static_cast<size_t>(K * THETA_DIM);
        const size_t sz_K = static_cast<size_t>(K);
        const size_t sz_proto = static_cast<size_t>(K * D);
        const size_t sz_phi = static_cast<size_t>(K * PHI_DIM);
        for (int b = 0; b < B; ++b) {
            auto& st = out[b];
            CUDA_CHECK(cudaMemcpy(st.reg_M.data(), d_reg_M + b * sz_M, sz_M * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(st.reg_theta.data(), d_reg_theta + b * sz_th, sz_th * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(st.reg_lp_base.data(), d_reg_lp_base + b * sz_K, sz_K * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(st.reg_phi.data(), d_reg_phi + b * sz_phi, sz_phi * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(st.reg_cand2.data(), d_reg_cand2 + b * sz_proto, sz_proto * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(st.reg_best_cos.data(), d_reg_best_cos + b * sz_K, sz_K * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(st.reg_wake_target.data(), d_reg_wake_target + b * sz_K, sz_K * sizeof(int), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(st.reg_rest_in.data(), d_reg_rest_in + b * sz_K, sz_K * sizeof(uint8_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(st.reg_wake_in.data(), d_reg_wake_in + b * sz_K, sz_K * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(st.asm_wake_cooldown.data(), d_cooldown_in + b * sz_K, sz_K * sizeof(int), cudaMemcpyDeviceToHost));
        }
    }

    void release() {
        cudaFree(d_op_v); cudaFree(d_op_u); cudaFree(d_op_J);
        cudaFree(d_reg_M); cudaFree(d_reg_theta); cudaFree(d_reg_lp_base);
        cudaFree(d_reg_proto); cudaFree(d_reg_phi); cudaFree(d_reg_cand2);
        cudaFree(d_reg_best_cos); cudaFree(d_reg_wake_target);
        cudaFree(d_reg_rest_in); cudaFree(d_reg_rest_out);
        cudaFree(d_reg_wake_in); cudaFree(d_reg_wake_out);
        cudaFree(d_cooldown_in); cudaFree(d_cooldown_out); cudaFree(d_has_struct);
        cudaFree(d_bank_keys); cudaFree(d_bank_active);
    }
};

// ---------------- Parity & Leakage Verification ----------------
struct ParityReport {
    int B = 0;
    int K = 0;
    int M_dur = 0;
    int probe_k = 0;
    int ticks = 0;
    double max_abs_diff_M = 0.0;
    double max_abs_diff_theta = 0.0;
    double max_abs_diff_lp_base = 0.0;
    double max_abs_diff_phi = 0.0;
    double max_abs_diff_cand2 = 0.0;
    double max_abs_diff_best_cos = 0.0;
    double max_abs_diff_overall = 0.0;
    int rest_mismatches = 0;
    int cooldown_mismatches = 0;
    int wake_target_mismatches = 0;
    int wake_in_mismatches = 0;
    double max_abs_diff_vs_isolated_b1 = 0.0;
    int discrete_mismatches_vs_isolated_b1 = 0;
    bool passed = false;
};

double max_abs_vec_diff(const std::vector<float>& a, const std::vector<float>& b) {
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        double d = std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
        if (d > m) m = d;
    }
    return m;
}

ParityReport run_cohort_parity(int B, int K, int M_dur, int probe_k, int ticks) {
    std::vector<V12State> init_cohort;
    init_cohort.reserve(B);
    for (int b = 0; b < B; ++b) {
        init_cohort.push_back(init_state(K, M_dur, 20261228u + static_cast<uint32_t>(b) * 7919u));
    }

    // 1. CPU reference (each individual stepped independently)
    std::vector<V12State> cpu_cohort = init_cohort;
    for (int t = 0; t < ticks; ++t) {
        for (int b = 0; b < B; ++b) {
            cpu_tick_v12(cpu_cohort[b], static_cast<uint64_t>(t), probe_k);
        }
    }

    // 2. Batched GPU cohort (blockIdx.y = b)
    std::vector<V12State> gpu_cohort = init_cohort;
    CohortGpuContext ctx;
    ctx.allocate_and_upload(init_cohort);
    for (int t = 0; t < ticks; ++t) {
        ctx.step(static_cast<uint64_t>(t), probe_k);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    ctx.download(gpu_cohort);
    ctx.release();

    // 3. Isolated B=1 GPU runs per individual to prove zero cross-individual leakage
    std::vector<V12State> iso_gpu(B);
    for (int b = 0; b < B; ++b) {
        std::vector<V12State> single{init_cohort[b]};
        iso_gpu[b] = init_cohort[b];
        CohortGpuContext sctx;
        sctx.allocate_and_upload(single);
        for (int t = 0; t < ticks; ++t) {
            sctx.step(static_cast<uint64_t>(t), probe_k);
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<V12State> single_out{iso_gpu[b]};
        sctx.download(single_out);
        iso_gpu[b] = std::move(single_out[0]);
        sctx.release();
    }

    ParityReport pr;
    pr.B = B;
    pr.K = K;
    pr.M_dur = M_dur;
    pr.probe_k = probe_k;
    pr.ticks = ticks;

    for (int b = 0; b < B; ++b) {
        pr.max_abs_diff_M = std::max(pr.max_abs_diff_M, max_abs_vec_diff(cpu_cohort[b].reg_M, gpu_cohort[b].reg_M));
        pr.max_abs_diff_theta = std::max(pr.max_abs_diff_theta, max_abs_vec_diff(cpu_cohort[b].reg_theta, gpu_cohort[b].reg_theta));
        pr.max_abs_diff_lp_base = std::max(pr.max_abs_diff_lp_base, max_abs_vec_diff(cpu_cohort[b].reg_lp_base, gpu_cohort[b].reg_lp_base));
        pr.max_abs_diff_phi = std::max(pr.max_abs_diff_phi, max_abs_vec_diff(cpu_cohort[b].reg_phi, gpu_cohort[b].reg_phi));
        pr.max_abs_diff_cand2 = std::max(pr.max_abs_diff_cand2, max_abs_vec_diff(cpu_cohort[b].reg_cand2, gpu_cohort[b].reg_cand2));
        pr.max_abs_diff_best_cos = std::max(pr.max_abs_diff_best_cos, max_abs_vec_diff(cpu_cohort[b].reg_best_cos, gpu_cohort[b].reg_best_cos));

        for (int k = 0; k < K; ++k) {
            if (cpu_cohort[b].reg_rest_in[k] != gpu_cohort[b].reg_rest_in[k]) ++pr.rest_mismatches;
            if (cpu_cohort[b].asm_wake_cooldown[k] != gpu_cohort[b].asm_wake_cooldown[k]) ++pr.cooldown_mismatches;
            if (cpu_cohort[b].reg_wake_target[k] != gpu_cohort[b].reg_wake_target[k]) ++pr.wake_target_mismatches;
            if (cpu_cohort[b].reg_wake_in[k] != gpu_cohort[b].reg_wake_in[k]) ++pr.wake_in_mismatches;
        }

        double iso_diff = std::max({
            max_abs_vec_diff(iso_gpu[b].reg_M, gpu_cohort[b].reg_M),
            max_abs_vec_diff(iso_gpu[b].reg_theta, gpu_cohort[b].reg_theta),
            max_abs_vec_diff(iso_gpu[b].reg_lp_base, gpu_cohort[b].reg_lp_base),
            max_abs_vec_diff(iso_gpu[b].reg_phi, gpu_cohort[b].reg_phi),
            max_abs_vec_diff(iso_gpu[b].reg_cand2, gpu_cohort[b].reg_cand2),
            max_abs_vec_diff(iso_gpu[b].reg_best_cos, gpu_cohort[b].reg_best_cos)
        });
        pr.max_abs_diff_vs_isolated_b1 = std::max(pr.max_abs_diff_vs_isolated_b1, iso_diff);

        for (int k = 0; k < K; ++k) {
            if (iso_gpu[b].reg_rest_in[k] != gpu_cohort[b].reg_rest_in[k]) ++pr.discrete_mismatches_vs_isolated_b1;
            if (iso_gpu[b].asm_wake_cooldown[k] != gpu_cohort[b].asm_wake_cooldown[k]) ++pr.discrete_mismatches_vs_isolated_b1;
            if (iso_gpu[b].reg_wake_target[k] != gpu_cohort[b].reg_wake_target[k]) ++pr.discrete_mismatches_vs_isolated_b1;
            if (iso_gpu[b].reg_wake_in[k] != gpu_cohort[b].reg_wake_in[k]) ++pr.discrete_mismatches_vs_isolated_b1;
        }
    }

    pr.max_abs_diff_overall = std::max({
        pr.max_abs_diff_M, pr.max_abs_diff_theta, pr.max_abs_diff_lp_base,
        pr.max_abs_diff_phi, pr.max_abs_diff_cand2, pr.max_abs_diff_best_cos
    });

    int total_disc = pr.rest_mismatches + pr.cooldown_mismatches + pr.wake_target_mismatches + pr.wake_in_mismatches;
    pr.passed = (pr.max_abs_diff_overall <= 1e-5) &&
                (total_disc == 0) &&
                (pr.max_abs_diff_vs_isolated_b1 == 0.0) &&
                (pr.discrete_mismatches_vs_isolated_b1 == 0);
    return pr;
}

// ---------------- Cohort Throughput Benchmark ----------------
struct CohortBenchResult {
    int B = 0;
    int K = 0;
    int M_dur = 0;
    int probe_k = 0;
    int warmup_ticks = 0;
    int timed_ticks = 0;
    double wall_ms = 0.0;
    double cuda_event_ms = 0.0;
    double us_per_cohort_tick = 0.0;
    double us_per_individual_tick = 0.0;
    double individual_ticks_per_sec = 0.0;
    double sim_individual_hours_per_wall_sec = 0.0;
    double speedup_vs_b1 = 1.0;
    MemoryFootprint mem{};
    double gpu_alloc_mib = 0.0;
    double pct_of_l2_alloc = 0.0;
    double full_ws_mib = 0.0;
    double pct_of_l2_full_ws = 0.0;
    bool fits_in_l2_alloc = false;
    bool fits_in_l2_full_ws = false;
};

CohortBenchResult run_cohort_bench(int B, int K, int M_dur, int probe_k,
                                   int warmup_ticks, int timed_ticks, int l2_bytes) {
    std::vector<V12State> cohort;
    cohort.reserve(B);
    for (int b = 0; b < B; ++b) {
        uint32_t seed = 424242u + static_cast<uint32_t>(b * 7919 + K * 1009 + M_dur);
        cohort.push_back(init_state(K, M_dur, seed));
    }

    CohortGpuContext ctx;
    ctx.allocate_and_upload(cohort);

    for (int t = 0; t < warmup_ticks; ++t) {
        ctx.step(static_cast<uint64_t>(t), probe_k);
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t ev_start, ev_stop;
    CUDA_CHECK(cudaEventCreate(&ev_start));
    CUDA_CHECK(cudaEventCreate(&ev_stop));

    auto t0 = std::chrono::steady_clock::now();
    CUDA_CHECK(cudaEventRecord(ev_start));
    for (int t = 0; t < timed_ticks; ++t) {
        ctx.step(static_cast<uint64_t>(warmup_ticks + t), probe_k);
    }
    CUDA_CHECK(cudaEventRecord(ev_stop));
    CUDA_CHECK(cudaEventSynchronize(ev_stop));
    auto t1 = std::chrono::steady_clock::now();

    float cuda_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&cuda_ms, ev_start, ev_stop));
    CUDA_CHECK(cudaEventDestroy(ev_start));
    CUDA_CHECK(cudaEventDestroy(ev_stop));
    ctx.release();

    double wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    CohortBenchResult r;
    r.B = B;
    r.K = K;
    r.M_dur = M_dur;
    r.probe_k = probe_k;
    r.warmup_ticks = warmup_ticks;
    r.timed_ticks = timed_ticks;
    r.wall_ms = wall_ms;
    r.cuda_event_ms = static_cast<double>(cuda_ms);
    r.us_per_cohort_tick = (r.wall_ms * 1000.0) / static_cast<double>(timed_ticks);
    r.us_per_individual_tick = r.us_per_cohort_tick / static_cast<double>(B);
    r.individual_ticks_per_sec = 1e6 / r.us_per_individual_tick;
    r.sim_individual_hours_per_wall_sec = r.individual_ticks_per_sec / TICKS_PER_SIM_HOUR_10HZ;
    r.mem = compute_memory_footprint(B, K, M_dur);
    r.gpu_alloc_mib = static_cast<double>(r.mem.gpu_alloc_bytes) / (1024.0 * 1024.0);
    r.pct_of_l2_alloc = 100.0 * static_cast<double>(r.mem.gpu_alloc_bytes) / static_cast<double>(l2_bytes);
    r.full_ws_mib = static_cast<double>(r.mem.full_working_set_bytes) / (1024.0 * 1024.0);
    r.pct_of_l2_full_ws = 100.0 * static_cast<double>(r.mem.full_working_set_bytes) / static_cast<double>(l2_bytes);
    r.fits_in_l2_alloc = (r.mem.gpu_alloc_bytes <= static_cast<size_t>(l2_bytes));
    r.fits_in_l2_full_ws = (r.mem.full_working_set_bytes <= static_cast<size_t>(l2_bytes));
    return r;
}

} // namespace

int main() {
    cudaDeviceProp prop{};
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    int l2_bytes = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&l2_bytes, cudaDevAttrL2CacheSize, dev));

    std::cout << "=== SynapticContinuum C09 Wave 11B: Batched Multi-Individual GPU Cohort Throughput ===\n";
    std::cout << "Device: " << prop.name << " (sm_" << prop.major << prop.minor
              << ", SMs=" << prop.multiProcessorCount
              << ", L2=" << std::fixed << std::setprecision(1) << (l2_bytes / (1024.0 * 1024.0)) << " MiB"
              << ", VRAM=" << (prop.totalGlobalMem / (1024.0 * 1024.0)) << " MiB)\n\n";

    // 1. CPU<->GPU parity & zero cross-individual leakage check on B=4
    constexpr int PARITY_B = 4;
    constexpr int PARITY_K = 64;
    constexpr int PARITY_TICKS = 50;
    constexpr int PROBE_K = 64;
    std::cout << "[1] Multi-Individual CPU<->GPU Parity & Isolation Check (B=" << PARITY_B
              << ", K=" << PARITY_K << ", probe_k=" << PROBE_K << ", " << PARITY_TICKS << " ticks):\n";

    ParityReport pr_512 = run_cohort_parity(PARITY_B, PARITY_K, 512, PROBE_K, PARITY_TICKS);
    ParityReport pr_2048 = run_cohort_parity(PARITY_B, PARITY_K, 2048, PROBE_K, PARITY_TICKS);

    auto print_parity = [](const char* label, const ParityReport& p) {
        int disc = p.rest_mismatches + p.cooldown_mismatches + p.wake_target_mismatches + p.wake_in_mismatches;
        std::cout << std::scientific << std::setprecision(3)
                  << "  " << label
                  << ": max_abs_diff=" << p.max_abs_diff_overall
                  << " (M=" << p.max_abs_diff_M
                  << ", theta=" << p.max_abs_diff_theta
                  << ", phi=" << p.max_abs_diff_phi
                  << ", cand2=" << p.max_abs_diff_cand2
                  << ", best_cos=" << p.max_abs_diff_best_cos << ")"
                  << " disc_mismatch=" << disc
                  << " vs_iso_b1_diff=" << p.max_abs_diff_vs_isolated_b1
                  << " vs_iso_b1_disc=" << p.discrete_mismatches_vs_isolated_b1
                  << " -> " << (p.passed ? "PASS" : "FAIL") << "\n"
                  << std::fixed;
    };
    print_parity("B4_K64_M512 ", pr_512);
    print_parity("B4_K64_M2048", pr_2048);
    std::cout << "\n";

    // 2. Cohort batch sweep: B = 1, 4, 8, 16, 32, 64 at M_dur = 512 and M_dur = 2048
    constexpr int K = 64;
    constexpr int WARMUP_TICKS = 200;
    constexpr int TIMED_TICKS = 2000;
    const std::vector<int> batch_sizes = {1, 4, 8, 16, 32, 64};
    const std::vector<int> m_durs = {512, 2048};

    std::vector<CohortBenchResult> all_results;
    for (int M_dur : m_durs) {
        std::cout << "[2] Cohort Sweep: K=" << K << ", M_dur=" << M_dur
                  << ", probe_k=" << PROBE_K << ", timed_ticks=" << TIMED_TICKS << "\n";
        std::cout << "  B   | wall_ms | cuda_ms | us/cohort | us/indiv  | indiv_t/s   | sim_h/s  | vs_B1 | alloc_MiB (%L2)  | full_ws_MiB (%L2)\n";
        double b1_us_per_ind = 0.0;
        for (int B : batch_sizes) {
            auto r = run_cohort_bench(B, K, M_dur, PROBE_K, WARMUP_TICKS, TIMED_TICKS, l2_bytes);
            if (B == 1) b1_us_per_ind = r.us_per_individual_tick;
            r.speedup_vs_b1 = (r.us_per_individual_tick > 0.0) ? (b1_us_per_ind / r.us_per_individual_tick) : 1.0;
            all_results.push_back(r);

            std::cout << "  " << std::setw(3) << r.B
                      << " | " << std::setw(7) << std::setprecision(2) << r.wall_ms
                      << " | " << std::setw(7) << std::setprecision(2) << r.cuda_event_ms
                      << " | " << std::setw(9) << std::setprecision(3) << r.us_per_cohort_tick
                      << " | " << std::setw(9) << std::setprecision(4) << r.us_per_individual_tick
                      << " | " << std::setw(11) << std::setprecision(1) << r.individual_ticks_per_sec
                      << " | " << std::setw(8) << std::setprecision(2) << r.sim_individual_hours_per_wall_sec
                      << " | " << std::setw(4) << std::setprecision(2) << r.speedup_vs_b1 << "x"
                      << " | " << std::setw(6) << std::setprecision(2) << r.gpu_alloc_mib
                      << " (" << std::setw(5) << std::setprecision(1) << r.pct_of_l2_alloc << "%)"
                      << " | " << std::setw(6) << std::setprecision(2) << r.full_ws_mib
                      << " (" << std::setw(5) << std::setprecision(1) << r.pct_of_l2_full_ws << "%)\n";
        }
        std::cout << "\n";
    }

    // Write structured JSON report
    std::filesystem::create_directories("docs/campaign09_evidence");
    const std::string out_path = "docs/campaign09_evidence/wave11b_gpu_cohort_throughput.json";
    std::ofstream jf(out_path);
    jf << "{\n";
    jf << "  \"experiment\": \"c09_wave11b_gpu_cohort_throughput\",\n";
    jf << "  \"device\": \"" << prop.name << "\",\n";
    jf << "  \"arch\": \"sm_" << prop.major << prop.minor << "\",\n";
    jf << "  \"sm_count\": " << prop.multiProcessorCount << ",\n";
    jf << "  \"l2_cache_bytes\": " << l2_bytes << ",\n";
    jf << "  \"vram_total_bytes\": " << prop.totalGlobalMem << ",\n";
    jf << "  \"config\": {\n";
    jf << "    \"D\": " << D << ", \"M_op\": " << M_OP << ", \"phi_dim\": " << PHI_DIM
       << ", \"K\": " << K << ", \"probe_k\": " << PROBE_K
       << ", \"block_threads\": " << BLOCK_THREADS
       << ", \"warmup_ticks\": " << WARMUP_TICKS
       << ", \"timed_ticks\": " << TIMED_TICKS
       << ", \"ticks_per_sim_hour_10hz\": " << static_cast<int>(TICKS_PER_SIM_HOUR_10HZ)
       << ", \"batch_sizes\": [1, 4, 8, 16, 32, 64]"
       << ", \"m_durs\": [512, 2048]\n";
    jf << "  },\n";

    auto emit_parity = [&](const char* label, const ParityReport& p, bool comma) {
        jf << "    \"" << label << "\": {\n";
        jf << "      \"B\": " << p.B << ", \"K\": " << p.K << ", \"M_dur\": " << p.M_dur
           << ", \"probe_k\": " << p.probe_k << ", \"ticks\": " << p.ticks << ",\n";
        jf << std::scientific << std::setprecision(6)
           << "      \"max_abs_diff_M\": " << p.max_abs_diff_M << ",\n"
           << "      \"max_abs_diff_theta\": " << p.max_abs_diff_theta << ",\n"
           << "      \"max_abs_diff_lp_base\": " << p.max_abs_diff_lp_base << ",\n"
           << "      \"max_abs_diff_phi\": " << p.max_abs_diff_phi << ",\n"
           << "      \"max_abs_diff_cand2\": " << p.max_abs_diff_cand2 << ",\n"
           << "      \"max_abs_diff_best_cos\": " << p.max_abs_diff_best_cos << ",\n"
           << "      \"max_abs_diff_overall\": " << p.max_abs_diff_overall << ",\n"
           << std::fixed
           << "      \"rest_mismatches\": " << p.rest_mismatches << ",\n"
           << "      \"cooldown_mismatches\": " << p.cooldown_mismatches << ",\n"
           << "      \"wake_target_mismatches\": " << p.wake_target_mismatches << ",\n"
           << "      \"wake_in_mismatches\": " << p.wake_in_mismatches << ",\n"
           << std::scientific << std::setprecision(6)
           << "      \"max_abs_diff_vs_isolated_b1\": " << p.max_abs_diff_vs_isolated_b1 << ",\n"
           << std::fixed
           << "      \"discrete_mismatches_vs_isolated_b1\": " << p.discrete_mismatches_vs_isolated_b1 << ",\n"
           << "      \"passed\": " << (p.passed ? "true" : "false") << "\n";
        jf << "    }" << (comma ? "," : "") << "\n";
    };

    jf << "  \"cpu_gpu_parity\": {\n";
    emit_parity("B4_K64_M512_probe_k_64", pr_512, true);
    emit_parity("B4_K64_M2048_probe_k_64", pr_2048, false);
    jf << "  },\n";

    jf << "  \"cohort_sweep\": [\n";
    for (size_t i = 0; i < all_results.size(); ++i) {
        const auto& r = all_results[i];
        jf << "    {\n";
        jf << "      \"B\": " << r.B << ", \"K\": " << r.K << ", \"M_dur\": " << r.M_dur
           << ", \"probe_k\": " << r.probe_k << ",\n";
        jf << std::fixed << std::setprecision(4)
           << "      \"wall_ms\": " << r.wall_ms << ",\n"
           << "      \"cuda_event_ms\": " << r.cuda_event_ms << ",\n"
           << "      \"us_per_cohort_tick\": " << r.us_per_cohort_tick << ",\n"
           << "      \"us_per_individual_tick\": " << r.us_per_individual_tick << ",\n"
           << std::setprecision(1)
           << "      \"individual_ticks_per_sec\": " << r.individual_ticks_per_sec << ",\n"
           << std::setprecision(4)
           << "      \"sim_individual_hours_per_wall_sec\": " << r.sim_individual_hours_per_wall_sec << ",\n"
           << "      \"speedup_vs_b1\": " << r.speedup_vs_b1 << ",\n"
           << "      \"gpu_alloc_bytes\": " << r.mem.gpu_alloc_bytes << ",\n"
           << std::setprecision(4)
           << "      \"gpu_alloc_mib\": " << r.gpu_alloc_mib << ",\n"
           << std::setprecision(2)
           << "      \"pct_of_32mib_l2_alloc\": " << r.pct_of_l2_alloc << ",\n"
           << "      \"fits_in_l2_alloc\": " << (r.fits_in_l2_alloc ? "true" : "false") << ",\n"
           << "      \"full_working_set_bytes\": " << r.mem.full_working_set_bytes << ",\n"
           << std::setprecision(4)
           << "      \"full_working_set_mib\": " << r.full_ws_mib << ",\n"
           << std::setprecision(2)
           << "      \"pct_of_32mib_l2_full_ws\": " << r.pct_of_l2_full_ws << ",\n"
           << "      \"fits_in_l2_full_ws\": " << (r.fits_in_l2_full_ws ? "true" : "false") << "\n";
        jf << "    }" << (i + 1 < all_results.size() ? "," : "") << "\n";
    }
    jf << "  ]\n";
    jf << "}\n";
    jf.close();

    std::cout << "Saved summary to " << out_path << "\n";
    return (pr_512.passed && pr_2048.passed) ? 0 : 2;
}
