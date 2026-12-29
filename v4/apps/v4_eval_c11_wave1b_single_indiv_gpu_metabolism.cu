// SynapticContinuum V4 — Campaign 11 Wave 1B (I106):
// Single-Individual Device-Resident Parallel Reflective Metabolism (B = 1 Individual!).
//
// Unlike C10 Wave 24A (which batched B=512 independent copies), ALL parallelism here
// comes from INSIDE ONE SINGLE INDIVIDUAL:
//   - M = 8, 16, 32 active local processes/operators -> P = M*(M-1)/2 interference pairs (up to 496 blocks!)
//   - N = 256, 512, 1024 archived transitions in R^64 (100% L2-resident on RTX 5060 Ti 32 MiB L2!)
//   - 1 threadblock (128 threads) per operator pair (a, b):
//       1) Parallel overlap + predictive disagreement + signed preference s_i across N archive items
//       2) Parallel split-half archive self-inquiry (even->c_tr, odd->t_oof) + bimodal SNR/kurtosis
//       3) Branchless warp-shuffle reductions (zero serial thread-0 inner loops!)
//   - Eventual-consistency multi-step device loop (ZERO per-step PCIe sync!) vs synchronous per-step PCIe
//   - Exact CPU reference parity check (max_abs_diff across all P pairs)!

#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <random>
#include <vector>

namespace {

constexpr int D = 64;
constexpr int BLOCK_THREADS = 128;

struct PairReflectiveResult {
    float overlap;
    float conflict;
    float t_oof;
    float bimodal_snr;
    float kurt;
    int   regime; // 0=quiet, 1=bifurcate, 2=inadequacy
    float c_sep[D];
};

__device__ __forceinline__ float warp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1)
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    return v;
}

__device__ __forceinline__ float block_sum_128(float v, float smem[4]) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    v = warp_sum(v);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    float out = (threadIdx.x < 4) ? smem[threadIdx.x] : 0.0f;
    if (warp == 0) out = warp_sum(out);
    if (threadIdx.x == 0) smem[0] = out;
    __syncthreads();
    float r = smem[0];
    __syncthreads();
    return r;
}

// 1 block = 1 operator pair (a, b) inside ONE single individual!
__global__ void single_indiv_reflective_interference_kernel(
    const float* __restrict__ op_v,     // [M x D]
    const float* __restrict__ op_u,     // [M x D]
    const float* __restrict__ op_sig,   // [M]
    const float* __restrict__ arch_x,   // [N x D]
    const float* __restrict__ arch_dy,  // [N x D]
    const int*   __restrict__ pair_a,   // [P]
    const int*   __restrict__ pair_b,   // [P]
    int P, int N,
    PairReflectiveResult* __restrict__ out_res)
{
    const int pid = blockIdx.x;
    if (pid >= P) return;
    const int tid = threadIdx.x; // 0..127

    const int a = pair_a[pid];
    const int b = pair_b[pid];

    __shared__ float s_va[D], s_vb[D], s_ua[D], s_ub[D];
    __shared__ float s_v1[D], s_v2[D], s_u1[D], s_u2[D];
    __shared__ float s_ctr[D], s_cfull[D];
    __shared__ float s_red[4];
    __shared__ float s_has_v2, s_has_u2;

    const float sig_a = op_sig[a];
    const float sig_b = op_sig[b];

    if (tid < D) {
        s_va[tid] = op_v[a * D + tid];
        s_vb[tid] = op_v[b * D + tid];
        s_ua[tid] = op_u[a * D + tid];
        s_ub[tid] = op_u[b * D + tid];
        s_v1[tid] = s_va[tid];
        s_u1[tid] = s_ua[tid];
        s_ctr[tid] = 0.0f;
        s_cfull[tid] = 0.0f;
    }
    __syncthreads();

    // Orthonormalize (v1, v2) and (u1, u2) in shared memory
    float n_v1 = block_sum_128(tid < D ? s_v1[tid] * s_v1[tid] : 0.0f, s_red);
    float inv_v1 = rsqrtf(fmaxf(1e-12f, n_v1));
    if (tid < D) s_v1[tid] *= inv_v1;
    __syncthreads();

    float p12 = block_sum_128(tid < D ? s_vb[tid] * s_v1[tid] : 0.0f, s_red);
    if (tid < D) s_v2[tid] = s_vb[tid] - p12 * s_v1[tid];
    __syncthreads();
    float n_v2 = sqrtf(block_sum_128(tid < D ? s_v2[tid] * s_v2[tid] : 0.0f, s_red));
    if (tid == 0) s_has_v2 = (n_v2 > 0.05f) ? 1.0f : 0.0f;
    if (tid < D && n_v2 > 0.05f) s_v2[tid] /= n_v2;
    __syncthreads();

    float n_u1 = block_sum_128(tid < D ? s_u1[tid] * s_u1[tid] : 0.0f, s_red);
    float inv_u1 = rsqrtf(fmaxf(1e-12f, n_u1));
    if (tid < D) s_u1[tid] *= inv_u1;
    __syncthreads();

    float pu = block_sum_128(tid < D ? s_ub[tid] * s_u1[tid] : 0.0f, s_red);
    if (tid < D) s_u2[tid] = s_ub[tid] - pu * s_u1[tid];
    __syncthreads();
    float n_u2 = sqrtf(block_sum_128(tid < D ? s_u2[tid] * s_u2[tid] : 0.0f, s_red));
    if (tid == 0) s_has_u2 = (n_u2 > 0.05f) ? 1.0f : 0.0f;
    if (tid < D && n_u2 > 0.05f) s_u2[tid] /= n_u2;
    __syncthreads();

    const float uab_dot = block_sum_128(tid < D ? s_ua[tid] * s_ub[tid] : 0.0f, s_red);

    // Pass 1: Parallel over archive items (128 threads stride N) -> overlap, conflict, s_pref, c_tr, c_full, bimodal stats
    float loc_ov = 0.0f, loc_dis = 0.0f;
    float loc_s2 = 0.0f, loc_s4 = 0.0f, loc_pvar = 0.0f;

    // Each thread processes archive items i = tid, tid+128, ...
    // Accumulate c_tr / c_full via atomicAdd to shared memory (64 floats) — very fast on sm_86/sm_120!
    for (int i = tid; i < N; i += BLOCK_THREADS) {
        const float* xi = arch_x + i * D;
        const float* yi = arch_dy + i * D;

        float phia = 0.0f, phib = 0.0f;
        float d_ua = 0.0f, d_ub = 0.0f, y2 = 0.0f;
        float c1 = 0.0f, c2 = 0.0f;
        float y_u1 = 0.0f, y_u2 = 0.0f;
        #pragma unroll 4
        for (int d = 0; d < D; ++d) {
            const float xv = xi[d];
            const float yv = yi[d];
            phia += s_va[d] * xv;
            phib += s_vb[d] * xv;
            d_ua += s_ua[d] * yv;
            d_ub += s_ub[d] * yv;
            y2   += yv * yv;
            c1   += s_v1[d] * xv;
            c2   += s_v2[d] * xv;
            y_u1 += s_u1[d] * yv;
            y_u2 += s_u2[d] * yv;
        }
        const float ca = sig_a * phia;
        const float cb = sig_b * phib;
        // ||pa - pb||^2 = ca^2 + cb^2 - 2*ca*cb*(ua.ub) (since ||ua||=||ub||=1)
        const float dm2 = fmaxf(0.0f, ca * ca + cb * cb - 2.0f * ca * cb * uab_dot);
        const float dm  = sqrtf(dm2);
        const float pm  = fmaxf(1e-6f, 0.5f * (fabsf(ca) + fabsf(cb)));
        loc_ov  += fminf(fabsf(phia), fabsf(phib));
        loc_dis += dm / pm;

        // err . diff = (y - 0.5*(ca*ua + cb*ub)) . (ca*ua - cb*ub)
        //            = ca*d_ua - cb*d_ub - 0.5*(ca^2 - cb^2)
        float sp = 0.0f;
        if (dm > 1e-4f) {
            sp = (ca * d_ua - cb * d_ub - 0.5f * (ca * ca - cb * cb)) / dm;
        }
        loc_s2 += sp * sp;
        loc_s4 += sp * sp * sp * sp;

        // Orthogonal residual norm^2 = y2 - y_u1^2 - has_u2 * y_u2^2
        float rperp2 = fmaxf(0.0f, y2 - y_u1 * y_u1 - s_has_u2 * (y_u2 * y_u2));
        loc_pvar += rperp2 / static_cast<float>(D - 2);

        // Accumulate c_tr (even i) and c_full (all i)
        const bool is_even = ((i & 1) == 0);
        const float hv2 = s_has_v2;
        for (int d = 0; d < D; ++d) {
            float xp = xi[d] - c1 * s_v1[d] - hv2 * c2 * s_v2[d];
            float contrib = sp * xp;
            atomicAdd(&s_cfull[d], contrib);
            if (is_even) atomicAdd(&s_ctr[d], contrib);
        }
    }
    __syncthreads();

    const float ov_mean  = block_sum_128(loc_ov, s_red) / static_cast<float>(N);
    const float dis_mean = block_sum_128(loc_dis, s_red) / static_cast<float>(N);
    const float var_conf = block_sum_128(loc_s2, s_red) / static_cast<float>(N);
    const float m4_conf  = block_sum_128(loc_s4, s_red) / static_cast<float>(N);
    const float var_n1d  = fmaxf(1e-6f, block_sum_128(loc_pvar, s_red) / static_cast<float>(N));

    // Normalize s_ctr and s_cfull
    float n_ctr = sqrtf(block_sum_128(tid < D ? s_ctr[tid] * s_ctr[tid] : 0.0f, s_red));
    if (tid < D && n_ctr > 1e-6f) s_ctr[tid] /= n_ctr;
    float n_cf = sqrtf(block_sum_128(tid < D ? s_cfull[tid] * s_cfull[tid] : 0.0f, s_red));
    if (tid < D && n_cf > 1e-6f) s_cfull[tid] /= n_cf;
    __syncthreads();

    // Pass 2: OOF validation on odd indices
    float loc_z = 0.0f, loc_z2 = 0.0f;
    int loc_nte = 0;
    for (int i = 1 + 2 * tid; i < N; i += 2 * BLOCK_THREADS) {
        const float* xi = arch_x + i * D;
        const float* yi = arch_dy + i * D;
        float phia = 0.0f, phib = 0.0f, d_ua = 0.0f, d_ub = 0.0f, c1 = 0.0f, c2 = 0.0f, dx_c = 0.0f;
        #pragma unroll 4
        for (int d = 0; d < D; ++d) {
            const float xv = xi[d];
            const float yv = yi[d];
            phia += s_va[d] * xv;
            phib += s_vb[d] * xv;
            d_ua += s_ua[d] * yv;
            d_ub += s_ub[d] * yv;
            c1   += s_v1[d] * xv;
            c2   += s_v2[d] * xv;
        }
        const float hv2 = s_has_v2;
        #pragma unroll 4
        for (int d = 0; d < D; ++d) {
            float xp = xi[d] - c1 * s_v1[d] - hv2 * c2 * s_v2[d];
            dx_c += s_ctr[d] * xp;
        }
        const float ca = sig_a * phia;
        const float cb = sig_b * phib;
        const float dm = sqrtf(fmaxf(0.0f, ca * ca + cb * cb - 2.0f * ca * cb * uab_dot));
        float sp = (dm > 1e-4f) ? ((ca * d_ua - cb * d_ub - 0.5f * (ca * ca - cb * cb)) / dm) : 0.0f;
        float prod = dx_c * sp;
        loc_z  += prod;
        loc_z2 += prod * prod;
        ++loc_nte;
    }

    const float sum_z  = block_sum_128(loc_z, s_red);
    const float sum_z2 = block_sum_128(loc_z2, s_red);
    const int   n_te   = N / 2;
    const float mean_z = (n_te > 1) ? (sum_z / static_cast<float>(n_te)) : 0.0f;
    const float var_z  = (n_te > 1) ? fmaxf(1e-12f, (sum_z2 / static_cast<float>(n_te)) - mean_z * mean_z) : 1.0f;
    const float t_oof  = mean_z / sqrtf(var_z / static_cast<float>(max(1, n_te)));
    const float b_snr  = var_conf / var_n1d;
    const float kurt   = (var_conf > 1e-8f) ? (m4_conf / (var_conf * var_conf)) : 3.0f;

    int reg = 0;
    if (ov_mean >= 0.25f && dis_mean >= 0.45f) {
        if (t_oof >= 3.0f) reg = 1;
        else if (b_snr > 3.5f && kurt < 2.65f) reg = 2;
    }

    if (tid == 0) {
        out_res[pid].overlap = ov_mean;
        out_res[pid].conflict = dis_mean;
        out_res[pid].t_oof = t_oof;
        out_res[pid].bimodal_snr = b_snr;
        out_res[pid].kurt = kurt;
        out_res[pid].regime = reg;
    }
    if (tid < D) {
        out_res[pid].c_sep[tid] = s_cfull[tid];
    }
}

// CPU Reference for exact parity & honest speedup comparison
void cpu_single_indiv_reflective_sweep(
    const std::vector<float>& op_v, const std::vector<float>& op_u, const std::vector<float>& op_sig,
    const std::vector<float>& arch_x, const std::vector<float>& arch_dy,
    const std::vector<int>& pair_a, const std::vector<int>& pair_b,
    int P, int N,
    std::vector<PairReflectiveResult>& out_res)
{
    auto dot = [](const float* a, const float* b) {
        float s = 0.0f;
        for (int d = 0; d < D; ++d) s += a[d] * b[d];
        return s;
    };
    out_res.resize(P);
    for (int pid = 0; pid < P; ++pid) {
        const int a = pair_a[pid], b = pair_b[pid];
        const float* va = &op_v[a * D];
        const float* vb = &op_v[b * D];
        const float* ua = &op_u[a * D];
        const float* ub = &op_u[b * D];
        const float sig_a = op_sig[a], sig_b = op_sig[b];

        float v1[D], v2[D], u1[D], u2[D];
        std::copy(va, va + D, v1);
        float nv1 = std::sqrt(std::max(1e-12f, dot(v1, v1)));
        for (int d = 0; d < D; ++d) v1[d] /= nv1;
        float p12 = dot(vb, v1);
        for (int d = 0; d < D; ++d) v2[d] = vb[d] - p12 * v1[d];
        float nv2 = std::sqrt(dot(v2, v2));
        bool hv2 = (nv2 > 0.05f);
        if (hv2) for (int d = 0; d < D; ++d) v2[d] /= nv2;

        std::copy(ua, ua + D, u1);
        float nu1 = std::sqrt(std::max(1e-12f, dot(u1, u1)));
        for (int d = 0; d < D; ++d) u1[d] /= nu1;
        float pu = dot(ub, u1);
        for (int d = 0; d < D; ++d) u2[d] = ub[d] - pu * u1[d];
        float nu2 = std::sqrt(dot(u2, u2));
        bool hu2 = (nu2 > 0.05f);
        if (hu2) for (int d = 0; d < D; ++d) u2[d] /= nu2;

        const float uab_dot = dot(ua, ub);
        float ov_sum = 0, dis_sum = 0, s2_sum = 0, s4_sum = 0, pvar_sum = 0;
        float c_tr[D]{}, c_full[D]{};
        std::vector<float> sp_arr(N, 0.0f);

        for (int i = 0; i < N; ++i) {
            const float* xi = &arch_x[i * D];
            const float* yi = &arch_dy[i * D];
            float phia = dot(va, xi), phib = dot(vb, xi);
            float d_ua = dot(ua, yi), d_ub = dot(ub, yi);
            float y2 = dot(yi, yi);
            float c1 = dot(v1, xi), c2 = dot(v2, xi);
            float yu1 = dot(u1, yi), yu2 = dot(u2, yi);
            float ca = sig_a * phia, cb = sig_b * phib;
            float dm = std::sqrt(std::max(0.0f, ca * ca + cb * cb - 2.0f * ca * cb * uab_dot));
            float pm = std::max(1e-6f, 0.5f * (std::fabs(ca) + std::fabs(cb)));
            ov_sum += std::min(std::fabs(phia), std::fabs(phib));
            dis_sum += dm / pm;
            float sp = (dm > 1e-4f) ? ((ca * d_ua - cb * d_ub - 0.5f * (ca * ca - cb * cb)) / dm) : 0.0f;
            sp_arr[i] = sp;
            s2_sum += sp * sp;
            s4_sum += sp * sp * sp * sp;
            float rperp2 = std::max(0.0f, y2 - yu1 * yu1 - (hu2 ? yu2 * yu2 : 0.0f));
            pvar_sum += rperp2 / static_cast<float>(D - 2);
            for (int d = 0; d < D; ++d) {
                float xp = xi[d] - c1 * v1[d] - (hv2 ? c2 * v2[d] : 0.0f);
                c_full[d] += sp * xp;
                if ((i & 1) == 0) c_tr[d] += sp * xp;
            }
        }
        float nctr = std::sqrt(dot(c_tr, c_tr));
        if (nctr > 1e-6f) for (int d = 0; d < D; ++d) c_tr[d] /= nctr;
        float ncf = std::sqrt(dot(c_full, c_full));
        if (ncf > 1e-6f) for (int d = 0; d < D; ++d) c_full[d] /= ncf;

        float sum_z = 0, sum_z2 = 0;
        int n_te = 0;
        for (int i = 1; i < N; i += 2) {
            const float* xi = &arch_x[i * D];
            float c1 = dot(v1, xi), c2 = dot(v2, xi);
            float dx_c = 0.0f;
            for (int d = 0; d < D; ++d) {
                float xp = xi[d] - c1 * v1[d] - (hv2 ? c2 * v2[d] : 0.0f);
                dx_c += c_tr[d] * xp;
            }
            float prod = dx_c * sp_arr[i];
            sum_z += prod; sum_z2 += prod * prod; ++n_te;
        }
        float mean_z = (n_te > 1) ? (sum_z / n_te) : 0.0f;
        float var_z = (n_te > 1) ? std::max(1e-12f, (sum_z2 / n_te) - mean_z * mean_z) : 1.0f;
        float t_oof = mean_z / std::sqrt(var_z / std::max(1, n_te));
        float ov_m = ov_sum / N, dis_m = dis_sum / N;
        float vc = s2_sum / N, vn = std::max(1e-6f, pvar_sum / N);
        float b_snr = vc / vn;
        float kurt = (vc > 1e-8f) ? ((s4_sum / N) / (vc * vc)) : 3.0f;
        int reg = 0;
        if (ov_m >= 0.25f && dis_m >= 0.45f) {
            if (t_oof >= 3.0f) reg = 1;
            else if (b_snr > 3.5f && kurt < 2.65f) reg = 2;
        }
        out_res[pid].overlap = ov_m;
        out_res[pid].conflict = dis_m;
        out_res[pid].t_oof = t_oof;
        out_res[pid].bimodal_snr = b_snr;
        out_res[pid].kurt = kurt;
        out_res[pid].regime = reg;
        std::copy(c_full, c_full + D, out_res[pid].c_sep);
    }
}

} // namespace

int main() {
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);
    std::printf("=== Campaign 11 Wave 1B (I106): Single-Individual Device-Resident Reflective Metabolism ===\n");
    std::printf("Device: %s | SMs=%d | L2=%d MiB\n",
                prop.name, prop.multiProcessorCount, prop.l2CacheSize / (1024 * 1024));

    struct Cfg { int M; int N; };
    Cfg cfgs[5] = { {8, 256}, {16, 256}, {16, 512}, {32, 512}, {32, 1024} };

    std::ofstream jf("docs/campaign11_evidence/wave1b_i106_single_indiv_gpu_metabolism.json");
    jf << "{\n  \"experiment\": \"c11_wave1b_i106_single_indiv_gpu_metabolism\",\n"
       << "  \"device\": \"" << prop.name << "\",\n"
       << "  \"sms\": " << prop.multiProcessorCount << ",\n"
       << "  \"l2_mib\": " << (prop.l2CacheSize / (1024 * 1024)) << ",\n"
       << "  \"configs\": [\n";

    for (int ci = 0; ci < 5; ++ci) {
        const int M = cfgs[ci].M;
        const int N = cfgs[ci].N;
        const int P = M * (M - 1) / 2;

        std::mt19937 rng(110600u + ci);
        std::normal_distribution<float> nd(0.0f, 1.0f);

        std::vector<float> h_v(M * D), h_u(M * D), h_sig(M, 1.2f);
        std::vector<float> h_x(N * D), h_dy(N * D);
        std::vector<int> h_pa, h_pb;
        for (int a = 0; a < M; ++a)
            for (int b = a + 1; b < M; ++b) { h_pa.push_back(a); h_pb.push_back(b); }

        // Plant structured conflict on pair (0, 1) and random orthonormal-ish others
        for (int m = 0; m < M; ++m) {
            float nv = 0, nu = 0;
            for (int d = 0; d < D; ++d) {
                h_v[m * D + d] = nd(rng);
                h_u[m * D + d] = nd(rng);
            }
            if (m == 1) {
                for (int d = 0; d < D; ++d) {
                    h_v[m * D + d] = h_v[d]; // shared cue with op 0!
                    h_u[m * D + d] = -h_u[d]; // conflicting outcome!
                }
            }
            for (int d = 0; d < D; ++d) { nv += h_v[m * D + d] * h_v[m * D + d]; nu += h_u[m * D + d] * h_u[m * D + d]; }
            nv = std::sqrt(nv); nu = std::sqrt(nu);
            for (int d = 0; d < D; ++d) { h_v[m * D + d] /= nv; h_u[m * D + d] /= nu; }
        }
        // Context axis orthogonal to v0
        std::vector<float> c_ax(D);
        float p0 = 0;
        for (int d = 0; d < D; ++d) { c_ax[d] = nd(rng); p0 += c_ax[d] * h_v[d]; }
        float nc = 0;
        for (int d = 0; d < D; ++d) { c_ax[d] -= p0 * h_v[d]; nc += c_ax[d] * c_ax[d]; }
        nc = std::sqrt(nc);
        for (int d = 0; d < D; ++d) c_ax[d] /= nc;

        for (int i = 0; i < N; ++i) {
            float qc = nd(rng);
            float qctx = (i < N / 2 ? +1.0f : -1.0f) * 1.1f;
            for (int d = 0; d < D; ++d) {
                h_x[i * D + d] = 0.25f * nd(rng) + qc * h_v[d] + qctx * c_ax[d];
                h_dy[i * D + d] = 1.2f * qc * (i < N / 2 ? h_u[d] : h_u[D + d]) + 0.12f * nd(rng);
            }
        }

        // CPU Reference timing
        std::vector<PairReflectiveResult> cpu_res;
        const int CPU_REPS = 5;
        auto tc0 = std::chrono::steady_clock::now();
        for (int r = 0; r < CPU_REPS; ++r) {
            cpu_single_indiv_reflective_sweep(h_v, h_u, h_sig, h_x, h_dy, h_pa, h_pb, P, N, cpu_res);
        }
        double cpu_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - tc0).count() / CPU_REPS;

        // GPU allocations
        float *d_v, *d_u, *d_sig, *d_x, *d_dy;
        int *d_pa, *d_pb;
        PairReflectiveResult *d_out;
        cudaMalloc(&d_v, M * D * sizeof(float));
        cudaMalloc(&d_u, M * D * sizeof(float));
        cudaMalloc(&d_sig, M * sizeof(float));
        cudaMalloc(&d_x, N * D * sizeof(float));
        cudaMalloc(&d_dy, N * D * sizeof(float));
        cudaMalloc(&d_pa, P * sizeof(int));
        cudaMalloc(&d_pb, P * sizeof(int));
        cudaMalloc(&d_out, P * sizeof(PairReflectiveResult));

        cudaMemcpy(d_v, h_v.data(), M * D * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_u, h_u.data(), M * D * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_sig, h_sig.data(), M * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_x, h_x.data(), N * D * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_dy, h_dy.data(), N * D * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_pa, h_pa.data(), P * sizeof(int), cudaMemcpyHostToDevice);
        cudaMemcpy(d_pb, h_pb.data(), P * sizeof(int), cudaMemcpyHostToDevice);

        cudaStream_t st; cudaStreamCreate(&st);
        cudaEvent_t ev0, ev1; cudaEventCreate(&ev0); cudaEventCreate(&ev1);

        // Warmup + parity check
        single_indiv_reflective_interference_kernel<<<P, BLOCK_THREADS, 0, st>>>(
            d_v, d_u, d_sig, d_x, d_dy, d_pa, d_pb, P, N, d_out);
        cudaStreamSynchronize(st);

        std::vector<PairReflectiveResult> gpu_res(P);
        cudaMemcpy(gpu_res.data(), d_out, P * sizeof(PairReflectiveResult), cudaMemcpyDeviceToHost);

        float max_diff_t = 0.0f, max_diff_c = 0.0f;
        int regime_mismatches = 0;
        for (int pid = 0; pid < P; ++pid) {
            max_diff_t = std::max(max_diff_t, std::fabs(gpu_res[pid].t_oof - cpu_res[pid].t_oof));
            if (gpu_res[pid].regime != cpu_res[pid].regime) ++regime_mismatches;
            for (int d = 0; d < D; ++d)
                max_diff_c = std::max(max_diff_c, std::fabs(gpu_res[pid].c_sep[d] - cpu_res[pid].c_sep[d]));
        }

        // Timed GPU device-resident eventual-consistency (ZERO per-sweep PCIe sync, 200 sweeps)
        const int GPU_REPS = 200;
        cudaEventRecord(ev0, st);
        for (int r = 0; r < GPU_REPS; ++r) {
            single_indiv_reflective_interference_kernel<<<P, BLOCK_THREADS, 0, st>>>(
                d_v, d_u, d_sig, d_x, d_dy, d_pa, d_pb, P, N, d_out);
        }
        cudaEventRecord(ev1, st);
        cudaEventSynchronize(ev1);
        float ms_async = 0.0f;
        cudaEventElapsedTime(&ms_async, ev0, ev1);
        double gpu_async_us = (ms_async * 1000.0) / GPU_REPS;

        // Timed GPU synchronous per-sweep PCIe round-trip (50 sweeps)
        const int SYNC_REPS = 50;
        cudaEventRecord(ev0, st);
        for (int r = 0; r < SYNC_REPS; ++r) {
            single_indiv_reflective_interference_kernel<<<P, BLOCK_THREADS, 0, st>>>(
                d_v, d_u, d_sig, d_x, d_dy, d_pa, d_pb, P, N, d_out);
            cudaMemcpyAsync(gpu_res.data(), d_out, P * sizeof(PairReflectiveResult), cudaMemcpyDeviceToHost, st);
            cudaStreamSynchronize(st);
        }
        cudaEventRecord(ev1, st);
        cudaEventSynchronize(ev1);
        float ms_sync = 0.0f;
        cudaEventElapsedTime(&ms_sync, ev0, ev1);
        double gpu_sync_us = (ms_sync * 1000.0) / SYNC_REPS;

        const double speedup_vs_cpu = cpu_us / gpu_async_us;
        const double speedup_async_vs_sync = gpu_sync_us / gpu_async_us;
        const size_t working_bytes = (M * D * 2 + N * D * 2) * sizeof(float) + P * sizeof(PairReflectiveResult);

        std::printf("  [M=%2d, P=%3d pairs, N=%4d] working=%4.1f KiB | CPU=%.1f us | GPU_sync=%.1f us | GPU_async=%.1f us | %.1fx vs CPU (%.2fx async/sync) | max_dt=%.2e max_dc=%.2e reg_mis=%d (pair0 reg=%d t=%.2f)\n",
                    M, P, N, working_bytes / 1024.0, cpu_us, gpu_sync_us, gpu_async_us,
                    speedup_vs_cpu, speedup_async_vs_sync, max_diff_t, max_diff_c, regime_mismatches,
                    gpu_res[0].regime, gpu_res[0].t_oof);

        jf << "    {\"M\": " << M << ", \"P\": " << P << ", \"N\": " << N
           << ", \"working_kib\": " << (working_bytes / 1024.0)
           << ", \"cpu_us\": " << cpu_us
           << ", \"gpu_sync_us\": " << gpu_sync_us
           << ", \"gpu_async_us\": " << gpu_async_us
           << ", \"speedup_vs_cpu\": " << speedup_vs_cpu
           << ", \"speedup_async_vs_sync\": " << speedup_async_vs_sync
           << ", \"max_diff_t_oof\": " << max_diff_t
           << ", \"max_diff_c_sep\": " << max_diff_c
           << ", \"regime_mismatches\": " << regime_mismatches
           << ", \"pair0_regime\": " << gpu_res[0].regime
           << ", \"pair0_t_oof\": " << gpu_res[0].t_oof
           << "}" << (ci < 4 ? "," : "") << "\n";

        cudaEventDestroy(ev0); cudaEventDestroy(ev1); cudaStreamDestroy(st);
        cudaFree(d_v); cudaFree(d_u); cudaFree(d_sig); cudaFree(d_x); cudaFree(d_dy);
        cudaFree(d_pa); cudaFree(d_pb); cudaFree(d_out);
    }
    jf << "  ]\n}\n";
    return 0;
}
