// SynapticContinuum V4 — Campaign 09 Wave 2 (x299 cuda:1, RTX 5060 Ti, sm_120)
// Research Worker D: Fused GPU-Resident V4SF v12 Active Functional Geometry
// Scaling, L2-Residency, Bounded-Budget Probing & CPU<->GPU Parity Benchmark.
//
// Evaluates:
//   1. K = 16, 64, 256 asynchronous heterogeneous regions x M_dur = 512 sparse durable
//      traces x M_op = 8 bilinear operators (v_m, u_m) + 8x8 commutator J (D = 64).
//   2. Per-tick fused CUDA kernel executing:
//        - Async local FitzHugh-Nagumo rest/wake update (zero bank-global naps!)
//          + refractory cooldown asm_wake_cooldown[k]
//        - Softmax over per-region asm_theta_reg[k][3x4] + QMC regime draw
//        - Phi(x) in R^16 functional-coordinate projection of active region prototype
//        - Bilinear operator + 8x8 commutator J 2-hop candidate generation
//        - Sparse durable-bank novelty check (M_dur, L2-resident)
//        - Cross-region wake pulse routing (commutator resonance, double-buffered)
//        - Per-region asm_theta_reg[k] policy-gradient update
//   3. Exact CPU<->GPU numerical parity verification (max_abs_diff < 1e-5) on K=64 slice.
//   4. Bounded-budget probing (probe_k = 64) vs full scan across M_dur = 128, 512, 2048.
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
constexpr int PHI_DIM = 2 * M_OP;  // 16
constexpr int N_REGIMES = 3;
constexpr int N_MOD = 4;           // [ten, lp, sat, ap]
constexpr int THETA_DIM = N_REGIMES * N_MOD; // 12
constexpr int BLOCK_THREADS = 64;  // 2 warps == D, clean reductions

constexpr float TAU_J = 0.25f;
constexpr float WAKE_RES_THRESH = 0.30f;
constexpr float NOVELTY_WAKE_THRESH = 0.22f;
constexpr int WAKE_COOLDOWN_TICKS = 28;
constexpr int STRIDE_COPRIME = 19; // odd => coprime to power-of-2 M_dur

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

// ---------------- Working-set accounting ----------------
struct WorkingSetBytes {
    size_t operators_bytes = 0;
    size_t region_state_bytes = 0;
    size_t durable_bank_bytes = 0;
    size_t total_bytes = 0;
};

WorkingSetBytes compute_working_set(int K, int M_dur) {
    WorkingSetBytes w;
    // v[M_OP*D] + u[M_OP*D] + J[M_OP*M_OP]
    w.operators_bytes = static_cast<size_t>(2 * M_OP * D + M_OP * M_OP) * sizeof(float);
    // Per region: M[4], theta[12], lp_base[1], proto[D], phi[PHI_DIM], cand2[D], best_cos[1],
    //             wake_target[1] (int), rest_in[1], rest_out[1], wake_in[1], wake_out[1],
    //             cooldown_in[1] (int), cooldown_out[1] (int), has_struct[1] (u8)
    size_t per_reg =
        static_cast<size_t>(N_MOD + THETA_DIM + 1 + D + PHI_DIM + D + 1) * sizeof(float) +
        static_cast<size_t>(3) * sizeof(int) +
        static_cast<size_t>(3) * sizeof(uint8_t) +
        static_cast<size_t>(2) * sizeof(uint32_t); // wake_in / wake_out
    w.region_state_bytes = static_cast<size_t>(K) * per_reg;
    // Sparse durable bank: keys[M_dur*D] + vals[M_dur*D] + active[M_dur]
    w.durable_bank_bytes = static_cast<size_t>(M_dur) * (static_cast<size_t>(2 * D) * sizeof(float) + sizeof(uint8_t));
    w.total_bytes = w.operators_bytes + w.region_state_bytes + w.durable_bank_bytes;
    return w;
}

// ---------------- Host state container ----------------
struct V12State {
    int K = 0;
    int M_dur = 0;
    std::vector<float> op_v;       // [M_OP * D]
    std::vector<float> op_u;       // [M_OP * D]
    std::vector<float> op_J;       // [M_OP * M_OP] J[m*M_OP + n] = <v_n, u_m>

    std::vector<float> reg_M;      // [K * 4]
    std::vector<float> reg_theta;  // [K * 12]
    std::vector<float> reg_lp_base;// [K]
    std::vector<float> reg_proto;  // [K * D]
    std::vector<float> reg_phi;    // [K * PHI_DIM]
    std::vector<float> reg_cand2;  // [K * D]
    std::vector<float> reg_best_cos; // [K]
    std::vector<int>   reg_wake_target; // [K]
    std::vector<uint8_t> reg_rest_in;   // [K]
    std::vector<uint8_t> reg_rest_out;  // [K]
    std::vector<uint32_t> reg_wake_in;  // [K]
    std::vector<uint32_t> reg_wake_out; // [K]
    std::vector<int>   asm_wake_cooldown;     // [K] (current / in)
    std::vector<int>   asm_wake_cooldown_out; // [K] (next / out)
    std::vector<uint8_t> reg_has_struct;  // [K]

    std::vector<float> bank_keys;  // [M_dur * D]
    std::vector<float> bank_vals;  // [M_dur * D]
    std::vector<uint8_t> bank_active; // [M_dur]
};

V12State init_state(int K, int M_dur, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> ur(0.0f, 1.0f);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    V12State st;
    st.K = K;
    st.M_dur = M_dur;

    // Build correlated bilinear operators (v_m, u_m) with genuine commutator bridges
    auto bv = rand_orthonormal_basis(rng, M_OP);
    auto bu_raw = rand_orthonormal_basis(rng, M_OP);
    st.op_v.assign(M_OP * D, 0.0f);
    st.op_u.assign(M_OP * D, 0.0f);
    st.op_J.assign(M_OP * M_OP, 0.0f);

    for (int m = 0; m < M_OP; ++m) {
        std::copy(bv[m].v, bv[m].v + D, st.op_v.data() + m * D);
        VecD um = bu_raw[m];
        // Couple operator m's output u_m to operator (m+1)%M_OP's input v_{m+1}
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

    // Initialize K heterogeneous regions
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
        // Stagger initial saturation so regions are genuinely asynchronous
        st.reg_M[k * N_MOD + 0] = 0.50f;
        st.reg_M[k * N_MOD + 1] = 0.30f;
        st.reg_M[k * N_MOD + 2] = 0.12f + 0.62f * ur(rng);
        st.reg_M[k * N_MOD + 3] = 0.40f;
        for (int i = 0; i < THETA_DIM; ++i) {
            st.reg_theta[k * THETA_DIM + i] = base_theta[i] + 0.08f * nd(rng);
        }
        // Mix operator-aligned prototypes so regions activate different operators and wake each other
        int m_anchor = k % M_OP;
        VecD p = rand_gauss(rng, 0.18f);
        for (int d = 0; d < D; ++d) {
            p.v[d] += 0.85f * st.op_v[m_anchor * D + d] + 0.40f * st.op_u[(m_anchor + M_OP - 1) % M_OP * D + d];
        }
        normalize_cpu(p.v, D);
        std::copy(p.v, p.v + D, st.reg_proto.data() + k * D);
        // ~12.5% noisy null regions (stay quiet)
        st.reg_has_struct[k] = (k % 8 == 7) ? 0u : 1u;
        st.reg_rest_in[k] = (ur(rng) < 0.35f) ? 1u : 0u;
    }

    // Sparse durable trace bank
    st.bank_keys.assign(static_cast<size_t>(M_dur) * D, 0.0f);
    st.bank_vals.assign(static_cast<size_t>(M_dur) * D, 0.0f);
    st.bank_active.assign(M_dur, 1u);
    for (int s = 0; s < M_dur; ++s) {
        VecD kv = rand_unit(rng);
        VecD vv = rand_unit(rng);
        // Seed a subset close to operator modes to exercise varied novelty scores
        if (s < M_dur / 4) {
            int m = s % M_OP;
            for (int d = 0; d < D; ++d) kv.v[d] = 0.70f * st.op_v[m * D + d] + 0.30f * kv.v[d];
            normalize_cpu(kv.v, D);
        }
        std::copy(kv.v, kv.v + D, st.bank_keys.data() + static_cast<size_t>(s) * D);
        std::copy(vv.v, vv.v + D, st.bank_vals.data() + static_cast<size_t>(s) * D);
    }

    return st;
}

// ---------------- CPU Reference Tick ----------------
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

        // Consume pending cross-region wake pulse if eligible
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

        // Softmax over plastic asm_theta_reg[k][3x4]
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

        // Phi(x) in R^16 projection of region prototype
        for (int m = 0; m < M_OP; ++m) {
            phi[m]        = dot_cpu(st.op_v.data() + m * D, proto, D);
            phi[M_OP + m] = dot_cpu(st.op_u.data() + m * D, proto, D);
        }

        // Bilinear operator + commutator 2-hop candidate generation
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

        // Sparse durable-bank novelty check (bounded-budget or full scan)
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

        // Cross-region wake pulse routing (commutator resonance with resting regions)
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

        // Per-region asm_theta_reg[k] policy-gradient update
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

// ---------------- Warp-shuffle reduction helpers (BLOCK_THREADS == 64 == 2 warps) ----------------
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
    float res = (threadIdx.x == 0) ? (s_warp2[0] + s_warp2[1]) : 0.0f;
    if (threadIdx.x == 0) s_warp2[0] = res;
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

// ---------------- Fused GPU Kernel ----------------
// 1 block per region k in [0..K-1], 64 threads per block (tid = 0..D-1)
__global__ void fused_v12_active_geom_kernel(
    const float* __restrict__ op_v,       // [M_OP * D]
    const float* __restrict__ op_u,       // [M_OP * D]
    const float* __restrict__ op_J,       // [M_OP * M_OP]
    float* __restrict__ reg_M,            // [K * 4]
    float* __restrict__ reg_theta,        // [K * 12]
    float* __restrict__ reg_lp_base,      // [K]
    const float* __restrict__ reg_proto,  // [K * D]
    float* __restrict__ reg_phi,          // [K * PHI_DIM]
    float* __restrict__ reg_cand2,        // [K * D]
    float* __restrict__ reg_best_cos,     // [K]
    int* __restrict__ reg_wake_target,    // [K]
    const uint8_t* __restrict__ reg_rest_in,   // [K]
    uint8_t* __restrict__ reg_rest_out,        // [K]
    const uint32_t* __restrict__ reg_wake_in,  // [K]
    uint32_t* __restrict__ reg_wake_out,       // [K]
    const int* __restrict__ asm_cooldown_in,   // [K]
    int* __restrict__ asm_cooldown_out,        // [K]
    const uint8_t* __restrict__ reg_has_struct,// [K]
    const float* __restrict__ bank_keys,       // [M_dur * D]
    const uint8_t* __restrict__ bank_active,   // [M_dur]
    int K, int M_dur, int probe_k, uint64_t tick)
{
    int k = blockIdx.x;
    if (k >= K) return;
    int tid = threadIdx.x; // 0..63 (== D)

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
    __shared__ float s_best_cos;

    // Step A: Async local FHN rest/wake + refractory cooldown (thread 0)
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

            // Step B: Softmax over per-region asm_theta_reg[k][3x4] + QMC draw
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

    // Load region prototype into shared memory
    float p_val = reg_proto[k * D + tid];
    s_proto[tid] = p_val;
    __syncthreads();

    // Step C: Phi(x) in R^16 projection (M_OP=8 pairs of <v_m, proto>, <u_m, proto>)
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

    // Step E: Sparse durable-bank novelty check (full scan or bounded-budget probe_k)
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
        s_best_cos = best_cos;
        reg_best_cos[k] = best_cos;
    }

    // Step F: Parallelized cross-region wake pulse routing (commutator resonance)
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
            if (res > l_res || (res == l_res && l_idx >= 0 && j < l_idx)) {
                if (res > l_res) {
                    l_res = res;
                    l_idx = j;
                }
            }
        }
        // Warp argmax reduction (deterministic lowest-index tie break)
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

    // Step G: Per-region asm_theta_reg[k] policy-gradient update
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

// ---------------- GPU Context ----------------
struct GpuContext {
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

    void allocate_and_upload(const V12State& st) {
        K = st.K;
        M_dur = st.M_dur;
        CUDA_CHECK(cudaMalloc(&d_op_v, st.op_v.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_op_u, st.op_u.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_op_J, st.op_J.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_reg_M, st.reg_M.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_reg_theta, st.reg_theta.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_reg_lp_base, st.reg_lp_base.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_reg_proto, st.reg_proto.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_reg_phi, st.reg_phi.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_reg_cand2, st.reg_cand2.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_reg_best_cos, st.reg_best_cos.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_reg_wake_target, st.reg_wake_target.size() * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_reg_rest_in, st.reg_rest_in.size() * sizeof(uint8_t)));
        CUDA_CHECK(cudaMalloc(&d_reg_rest_out, st.reg_rest_out.size() * sizeof(uint8_t)));
        CUDA_CHECK(cudaMalloc(&d_reg_wake_in, st.reg_wake_in.size() * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_reg_wake_out, st.reg_wake_out.size() * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_cooldown_in, st.asm_wake_cooldown.size() * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_cooldown_out, st.asm_wake_cooldown_out.size() * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_has_struct, st.reg_has_struct.size() * sizeof(uint8_t)));
        CUDA_CHECK(cudaMalloc(&d_bank_keys, st.bank_keys.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_bank_active, st.bank_active.size() * sizeof(uint8_t)));

        CUDA_CHECK(cudaMemcpy(d_op_v, st.op_v.data(), st.op_v.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_op_u, st.op_u.data(), st.op_u.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_op_J, st.op_J.data(), st.op_J.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_reg_M, st.reg_M.data(), st.reg_M.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_reg_theta, st.reg_theta.data(), st.reg_theta.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_reg_lp_base, st.reg_lp_base.data(), st.reg_lp_base.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_reg_proto, st.reg_proto.data(), st.reg_proto.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_reg_phi, st.reg_phi.data(), st.reg_phi.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_reg_cand2, st.reg_cand2.data(), st.reg_cand2.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_reg_best_cos, st.reg_best_cos.data(), st.reg_best_cos.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_reg_wake_target, st.reg_wake_target.data(), st.reg_wake_target.size() * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_reg_rest_in, st.reg_rest_in.data(), st.reg_rest_in.size() * sizeof(uint8_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_reg_rest_out, st.reg_rest_out.data(), st.reg_rest_out.size() * sizeof(uint8_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_reg_wake_in, st.reg_wake_in.data(), st.reg_wake_in.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_reg_wake_out, st.reg_wake_out.data(), st.reg_wake_out.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_cooldown_in, st.asm_wake_cooldown.data(), st.asm_wake_cooldown.size() * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_cooldown_out, st.asm_wake_cooldown_out.data(), st.asm_wake_cooldown_out.size() * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_has_struct, st.reg_has_struct.data(), st.reg_has_struct.size() * sizeof(uint8_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_bank_keys, st.bank_keys.data(), st.bank_keys.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_bank_active, st.bank_active.data(), st.bank_active.size() * sizeof(uint8_t), cudaMemcpyHostToDevice));
    }

    void step(uint64_t tick, int probe_k) {
        CUDA_CHECK(cudaMemsetAsync(d_reg_wake_out, 0, static_cast<size_t>(K) * sizeof(uint32_t)));
        fused_v12_active_geom_kernel<<<K, BLOCK_THREADS>>>(
            d_op_v, d_op_u, d_op_J,
            d_reg_M, d_reg_theta, d_reg_lp_base,
            d_reg_proto, d_reg_phi, d_reg_cand2,
            d_reg_best_cos, d_reg_wake_target,
            d_reg_rest_in, d_reg_rest_out,
            d_reg_wake_in, d_reg_wake_out,
            d_cooldown_in, d_cooldown_out, d_has_struct,
            d_bank_keys, d_bank_active,
            K, M_dur, probe_k, tick);
        std::swap(d_reg_rest_in, d_reg_rest_out);
        std::swap(d_reg_wake_in, d_reg_wake_out);
        std::swap(d_cooldown_in, d_cooldown_out);
    }

    void download(V12State& out) const {
        CUDA_CHECK(cudaMemcpy(out.reg_M.data(), d_reg_M, out.reg_M.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(out.reg_theta.data(), d_reg_theta, out.reg_theta.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(out.reg_lp_base.data(), d_reg_lp_base, out.reg_lp_base.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(out.reg_phi.data(), d_reg_phi, out.reg_phi.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(out.reg_cand2.data(), d_reg_cand2, out.reg_cand2.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(out.reg_best_cos.data(), d_reg_best_cos, out.reg_best_cos.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(out.reg_wake_target.data(), d_reg_wake_target, out.reg_wake_target.size() * sizeof(int), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(out.reg_rest_in.data(), d_reg_rest_in, out.reg_rest_in.size() * sizeof(uint8_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(out.reg_wake_in.data(), d_reg_wake_in, out.reg_wake_in.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(out.asm_wake_cooldown.data(), d_cooldown_in, out.asm_wake_cooldown.size() * sizeof(int), cudaMemcpyDeviceToHost));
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

struct ParityReport {
    int K = 0;
    int M_dur = 0;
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
    bool passed = false;
};

ParityReport run_parity(int K, int M_dur, int ticks, int probe_k) {
    V12State cpu = init_state(K, M_dur, 20261228u);
    V12State gpu_out = cpu;

    GpuContext ctx;
    ctx.allocate_and_upload(cpu);
    for (int t = 0; t < ticks; ++t) {
        cpu_tick_v12(cpu, static_cast<uint64_t>(t), probe_k);
        ctx.step(static_cast<uint64_t>(t), probe_k);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    ctx.download(gpu_out);
    ctx.release();

    auto max_diff = [](const std::vector<float>& a, const std::vector<float>& b) {
        double m = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            double d = std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
            if (d > m) m = d;
        }
        return m;
    };

    ParityReport pr;
    pr.K = K;
    pr.M_dur = M_dur;
    pr.ticks = ticks;
    pr.max_abs_diff_M = max_diff(cpu.reg_M, gpu_out.reg_M);
    pr.max_abs_diff_theta = max_diff(cpu.reg_theta, gpu_out.reg_theta);
    pr.max_abs_diff_lp_base = max_diff(cpu.reg_lp_base, gpu_out.reg_lp_base);
    pr.max_abs_diff_phi = max_diff(cpu.reg_phi, gpu_out.reg_phi);
    pr.max_abs_diff_cand2 = max_diff(cpu.reg_cand2, gpu_out.reg_cand2);
    pr.max_abs_diff_best_cos = max_diff(cpu.reg_best_cos, gpu_out.reg_best_cos);
    pr.max_abs_diff_overall = std::max({
        pr.max_abs_diff_M, pr.max_abs_diff_theta, pr.max_abs_diff_lp_base,
        pr.max_abs_diff_phi, pr.max_abs_diff_cand2, pr.max_abs_diff_best_cos
    });
    for (int k = 0; k < K; ++k) {
        if (cpu.reg_rest_in[k] != gpu_out.reg_rest_in[k]) ++pr.rest_mismatches;
        if (cpu.asm_wake_cooldown[k] != gpu_out.asm_wake_cooldown[k]) ++pr.cooldown_mismatches;
        if (cpu.reg_wake_target[k] != gpu_out.reg_wake_target[k]) ++pr.wake_target_mismatches;
        if (cpu.reg_wake_in[k] != gpu_out.reg_wake_in[k]) ++pr.wake_in_mismatches;
    }
    pr.passed = (pr.max_abs_diff_overall < 1e-5) &&
                (pr.rest_mismatches == 0) &&
                (pr.cooldown_mismatches == 0) &&
                (pr.wake_target_mismatches == 0) &&
                (pr.wake_in_mismatches == 0);
    return pr;
}

struct BenchResult {
    int K = 0;
    int M_dur = 0;
    std::string mode;
    int probe_k = 0;
    double us_per_tick = 0.0;
    double ticks_per_sec = 0.0;
    double est_24h_wall_s = 0.0;
    double est_72h_wall_s = 0.0;
    double speedup_vs_10hz = 0.0;
    WorkingSetBytes ws{};
    bool fits_in_l2 = false;
};

BenchResult run_bench(int K, int M_dur, int probe_k, const std::string& mode,
                      int warmup_ticks, int timed_ticks, int l2_bytes) {
    V12State st = init_state(K, M_dur, 424242u + static_cast<uint32_t>(K * 1009 + M_dur));
    GpuContext ctx;
    ctx.allocate_and_upload(st);

    for (int t = 0; t < warmup_ticks; ++t) {
        ctx.step(static_cast<uint64_t>(t), probe_k);
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t ev_start, ev_stop;
    CUDA_CHECK(cudaEventCreate(&ev_start));
    CUDA_CHECK(cudaEventCreate(&ev_stop));

    CUDA_CHECK(cudaEventRecord(ev_start));
    for (int t = 0; t < timed_ticks; ++t) {
        ctx.step(static_cast<uint64_t>(warmup_ticks + t), probe_k);
    }
    CUDA_CHECK(cudaEventRecord(ev_stop));
    CUDA_CHECK(cudaEventSynchronize(ev_stop));

    float elapsed_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, ev_start, ev_stop));
    CUDA_CHECK(cudaEventDestroy(ev_start));
    CUDA_CHECK(cudaEventDestroy(ev_stop));
    ctx.release();

    BenchResult br;
    br.K = K;
    br.M_dur = M_dur;
    br.mode = mode;
    br.probe_k = (probe_k > 0 && probe_k < M_dur) ? probe_k : M_dur;
    br.us_per_tick = (static_cast<double>(elapsed_ms) * 1000.0) / static_cast<double>(timed_ticks);
    br.ticks_per_sec = 1e6 / br.us_per_tick;
    br.est_24h_wall_s = (864000.0 * br.us_per_tick) * 1e-6;  // 24h @ 10 Hz
    br.est_72h_wall_s = (2592000.0 * br.us_per_tick) * 1e-6; // 72h @ 10 Hz
    br.speedup_vs_10hz = br.ticks_per_sec / 10.0;
    br.ws = compute_working_set(K, M_dur);
    br.fits_in_l2 = (br.ws.total_bytes < static_cast<size_t>(l2_bytes));
    return br;
}

} // namespace

int main() {
    cudaDeviceProp prop{};
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    int l2_bytes = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&l2_bytes, cudaDevAttrL2CacheSize, dev));

    std::cout << "=== SynapticContinuum C09 Wave 2: V4SF v12 GPU Scale & L2 Residency ===\n";
    std::cout << "Device: " << prop.name << " (sm_" << prop.major << prop.minor
              << ", SMs=" << prop.multiProcessorCount
              << ", L2=" << (l2_bytes / (1024 * 1024)) << " MiB"
              << ", VRAM=" << (prop.totalGlobalMem / (1024 * 1024)) << " MiB)\n\n";

    // 1. CPU <-> GPU numerical parity on K=64, M_dur=512 slice (50 ticks)
    std::cout << "[1] CPU<->GPU Numerical Parity (K=64, M_dur=512, M_op=8, 50 ticks):\n";
    ParityReport pr_full = run_parity(64, 512, 50, 0);
    ParityReport pr_probe = run_parity(64, 512, 50, 64);
    std::cout << std::scientific << std::setprecision(3)
              << "  full_scan  : max_abs_diff=" << pr_full.max_abs_diff_overall
              << " (M=" << pr_full.max_abs_diff_M
              << ", theta=" << pr_full.max_abs_diff_theta
              << ", phi=" << pr_full.max_abs_diff_phi
              << ", cand2=" << pr_full.max_abs_diff_cand2
              << ", best_cos=" << pr_full.max_abs_diff_best_cos << ")"
              << " discrete_mismatches=" << (pr_full.rest_mismatches + pr_full.cooldown_mismatches + pr_full.wake_target_mismatches + pr_full.wake_in_mismatches)
              << " -> " << (pr_full.passed ? "PASS" : "FAIL") << "\n"
              << "  probe_k=64 : max_abs_diff=" << pr_probe.max_abs_diff_overall
              << " discrete_mismatches=" << (pr_probe.rest_mismatches + pr_probe.cooldown_mismatches + pr_probe.wake_target_mismatches + pr_probe.wake_in_mismatches)
              << " -> " << (pr_probe.passed ? "PASS" : "FAIL") << "\n\n"
              << std::fixed;

    // 2. K scaling at M_dur=512 (full scan)
    constexpr int WARMUP_TICKS = 500;
    constexpr int TIMED_TICKS = 10000;
    std::vector<BenchResult> k_sweep;
    std::cout << "[2] Region Scaling (M_dur=512, M_op=8, full scan, " << TIMED_TICKS << " ticks):\n";
    for (int K : {16, 64, 256}) {
        auto r = run_bench(K, 512, 0, "full_scan", WARMUP_TICKS, TIMED_TICKS, l2_bytes);
        k_sweep.push_back(r);
        std::cout << "  K=" << std::setw(3) << K
                  << " | " << std::setw(7) << std::setprecision(3) << r.us_per_tick << " us/tick"
                  << " | ws=" << std::setw(7) << std::setprecision(2) << (r.ws.total_bytes / 1024.0) << " KiB"
                  << " (L2=" << (r.fits_in_l2 ? "YES" : "NO") << ")"
                  << " | 24h@10Hz=" << std::setprecision(2) << r.est_24h_wall_s << " s"
                  << " | 72h@10Hz=" << std::setprecision(2) << r.est_72h_wall_s << " s"
                  << " | " << std::setprecision(0) << r.speedup_vs_10hz << "x RT\n";
    }
    std::cout << "\n";

    // 3. M_dur scaling at K=64 and K=256: full scan vs bounded-budget probe_k=64
    std::vector<BenchResult> m_sweep;
    std::cout << "[3] Durable-Bank Scaling (probe_k=64 vs full scan, M_op=8, " << TIMED_TICKS << " ticks):\n";
    for (int K : {64, 256}) {
        for (int M_dur : {128, 512, 2048}) {
            auto r_full = run_bench(K, M_dur, 0, "full_scan", WARMUP_TICKS, TIMED_TICKS, l2_bytes);
            auto r_prob = run_bench(K, M_dur, 64, "probe_k_64", WARMUP_TICKS, TIMED_TICKS, l2_bytes);
            m_sweep.push_back(r_full);
            m_sweep.push_back(r_prob);
            std::cout << "  K=" << std::setw(3) << K << " M_dur=" << std::setw(4) << M_dur
                      << " | full=" << std::setw(6) << std::setprecision(3) << r_full.us_per_tick << " us/tick"
                      << " | probe64=" << std::setw(6) << std::setprecision(3) << r_prob.us_per_tick << " us/tick"
                      << " | ratio=" << std::setprecision(2) << (r_full.us_per_tick / r_prob.us_per_tick) << "x"
                      << " | ws=" << std::setprecision(2) << (r_full.ws.total_bytes / 1024.0) << " KiB\n";
        }
    }

    // Write compact summary JSON
    std::filesystem::create_directories("docs/campaign09_evidence");
    std::ofstream jf("docs/campaign09_evidence/wave2_gpu_scale.json");
    jf << "{\n";
    jf << "  \"experiment\": \"c09_wave2_gpu_scale\",\n";
    jf << "  \"device\": \"" << prop.name << "\",\n";
    jf << "  \"arch\": \"sm_" << prop.major << prop.minor << "\",\n";
    jf << "  \"sm_count\": " << prop.multiProcessorCount << ",\n";
    jf << "  \"l2_cache_bytes\": " << l2_bytes << ",\n";
    jf << "  \"vram_total_bytes\": " << prop.totalGlobalMem << ",\n";
    jf << "  \"config\": {\n";
    jf << "    \"D\": " << D << ", \"M_op\": " << M_OP << ", \"phi_dim\": " << PHI_DIM
       << ", \"block_threads\": " << BLOCK_THREADS
       << ", \"warmup_ticks\": " << WARMUP_TICKS << ", \"timed_ticks\": " << TIMED_TICKS << "\n";
    jf << "  },\n";

    auto emit_parity = [&](const char* label, const ParityReport& p, bool comma) {
        jf << "    \"" << label << "\": {\n";
        jf << "      \"K\": " << p.K << ", \"M_dur\": " << p.M_dur << ", \"ticks\": " << p.ticks << ",\n";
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
           << "      \"passed\": " << (p.passed ? "true" : "false") << "\n";
        jf << "    }" << (comma ? "," : "") << "\n";
    };

    jf << "  \"cpu_gpu_parity\": {\n";
    emit_parity("K64_M512_full_scan", pr_full, true);
    emit_parity("K64_M512_probe_k_64", pr_probe, false);
    jf << "  },\n";

    auto emit_results = [&](const std::vector<BenchResult>& rs) {
        for (size_t i = 0; i < rs.size(); ++i) {
            const auto& r = rs[i];
            jf << "    {\n";
            jf << "      \"K\": " << r.K << ", \"M_dur\": " << r.M_dur
               << ", \"mode\": \"" << r.mode << "\", \"probe_k\": " << r.probe_k << ",\n";
            jf << std::fixed << std::setprecision(4)
               << "      \"us_per_tick\": " << r.us_per_tick << ",\n"
               << std::setprecision(1)
               << "      \"ticks_per_sec\": " << r.ticks_per_sec << ",\n"
               << std::setprecision(3)
               << "      \"est_24h_wall_s\": " << r.est_24h_wall_s << ",\n"
               << "      \"est_72h_wall_s\": " << r.est_72h_wall_s << ",\n"
               << std::setprecision(1)
               << "      \"speedup_vs_10hz\": " << r.speedup_vs_10hz << ",\n"
               << "      \"operators_bytes\": " << r.ws.operators_bytes << ",\n"
               << "      \"region_state_bytes\": " << r.ws.region_state_bytes << ",\n"
               << "      \"durable_bank_bytes\": " << r.ws.durable_bank_bytes << ",\n"
               << "      \"total_working_set_bytes\": " << r.ws.total_bytes << ",\n"
               << "      \"fits_in_l2\": " << (r.fits_in_l2 ? "true" : "false") << "\n";
            jf << "    }" << (i + 1 < rs.size() ? "," : "") << "\n";
        }
    };

    jf << "  \"k_sweep_m512\": [\n";
    emit_results(k_sweep);
    jf << "  ],\n";
    jf << "  \"m_dur_probe_sweep\": [\n";
    emit_results(m_sweep);
    jf << "  ]\n";
    jf << "}\n";
    jf.close();

    std::cout << "\nSaved summary to docs/campaign09_evidence/wave2_gpu_scale.json\n";
    return (pr_full.passed && pr_probe.passed) ? 0 : 2;
}
