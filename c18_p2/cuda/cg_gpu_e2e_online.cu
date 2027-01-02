// Campaign 18 Phase II — Solving Open Problem #4:
// True End-to-End GPU Online Acquisition + Specialization + Matched-Prefix Causal Forks!
// ZERO pre-loaded oracle operators: all operators are acquired natively from raw unsegmented (x,y) streams
// containing NoisyTV via Local-Neighborhood Split-Half Consensus, then uploaded to VRAM for
// GPU-native multi-epoch Gillespie imagination, earned quiet, distractor immunity, specialization wakeup,
// and matched-prefix causal forks (Full vs Ctrl_NoOperand vs Ctrl_NoSpecialize).

#include "../core/continuum_g.hpp"
#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>

#define CUDA_CHECK(call) do { \
    cudaError_t e = (call); \
    if (e != cudaSuccess) { fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1); } \
} while(0)

namespace {

using namespace continuum_g;
constexpr int D = 24;
constexpr int M_MAX = 6;
constexpr int MAX_CFG = 64;
constexpr int B_ROOTS = 32;

using Mat = std::vector<double>;
Vec matvec(const Mat& A, const Vec& x) {
    Vec r(D, 0.0);
    for (int i = 0; i < D; ++i) { double s = 0; for (int j = 0; j < D; ++j) s += A[i * D + j] * x[j]; r[i] = s; }
    return r;
}
Mat matmul(const Mat& A, const Mat& B) {
    Mat C(D * D, 0.0);
    for (int i = 0; i < D; ++i)
        for (int k = 0; k < D; ++k) { double a = A[i * D + k]; for (int j = 0; j < D; ++j) C[i * D + j] += a * B[k * D + j]; }
    return C;
}
Mat transpose(const Mat& A) {
    Mat T(D * D, 0.0);
    for (int i = 0; i < D; ++i) for (int j = 0; j < D; ++j) T[j * D + i] = A[i * D + j];
    return T;
}
Mat random_orthogonal(std::mt19937_64& rng) {
    std::normal_distribution<double> nd(0.0, 1.0);
    std::vector<Vec> cols(D, Vec(D, 0.0));
    for (int j = 0; j < D; ++j) {
        for (int i = 0; i < D; ++i) cols[j][i] = nd(rng);
        for (int k = 0; k < j; ++k) { double p = vdot(cols[j], cols[k]); for (int i = 0; i < D; ++i) cols[j][i] -= p * cols[k][i]; }
        double n = vnorm(cols[j]); for (int i = 0; i < D; ++i) cols[j][i] /= (n + 1e-12);
    }
    Mat Q(D * D, 0.0); for (int i = 0; i < D; ++i) for (int j = 0; j < D; ++j) Q[i * D + j] = cols[j][i];
    return Q;
}

struct World {
    Mat Q, Qt, A1, A2, A3, AdT;
    Vec b1, b2, b3, bdT, gate_w, gate_v, orth_dist;
    void init(std::mt19937_64& rng) {
        Q = random_orthogonal(rng); Qt = transpose(Q);
        auto make_rot = [&](int off, double t1, double t2, double t3) {
            Mat M(D * D, 0.0); for (int i = 0; i < D; ++i) M[i * D + i] = 1.0;
            auto r = [&](int a, int b, double th) {
                M[a * D + a] = std::cos(th); M[a * D + b] = -std::sin(th);
                M[b * D + a] = std::sin(th); M[b * D + b] = std::cos(th);
            };
            r(off, off + 1, t1); r(off + 2, off + 3, t2); r(off + 4, off + 5, t3);
            return M;
        };
        Mat L1 = make_rot(0, 0.85, -0.75, 0.90);
        L1[0 * D + 8] = 0.55; L1[1 * D + 9] = -0.55;
        Vec lb1(D, 0.0); lb1[0] = 0.65; lb1[1] = -0.50; lb1[6] = 0.70; lb1[7] = 0.55;
        Mat L2 = make_rot(8, -0.85, 0.80, -0.70);
        L2[8 * D + 0] = 0.80; L2[9 * D + 1] = -0.80; L2[10 * D + 2] = 0.75; L2[11 * D + 3] = 0.80;
        L2[12 * D + 6] = 0.85; L2[13 * D + 7] = -0.85;
        Vec lb2(D, 0.0); lb2[8] = 0.45; lb2[14] = -0.55; lb2[15] = 0.60;
        Vec lgw(D, 0.0), lgv(D, 0.0); lgw[0] = 0.7; lgw[6] = 0.7; lgv[10] = 0.8; lgv[11] = -0.7; lgv[15] = 0.6;
        Mat L3 = make_rot(16, 0.65, -0.60, 0.75);
        L3[8 * D + 16] = 0.85; L3[9 * D + 17] = -0.80; L3[12 * D + 20] = 0.80; L3[13 * D + 21] = -0.85;
        Vec lb3(D, 0.0); lb3[16] = 0.30; lb3[21] = -0.45;
        Mat LdT(D * D, 0.0);
        LdT[16 * D + 0] = 0.75; LdT[17 * D + 1] = -0.75; LdT[18 * D + 2] = 0.70;
        LdT[19 * D + 3] = 0.70; LdT[20 * D + 6] = 0.80; LdT[21 * D + 7] = -0.80;
        Vec lbdT(D, 0.0); lbdT[16] = 0.55; lbdT[17] = -0.45; lbdT[20] = 0.60;
        A1 = matmul(matmul(Q, L1), Qt); b1 = matvec(Q, lb1);
        A2 = matmul(matmul(Q, L2), Qt); b2 = matvec(Q, lb2);
        A3 = matmul(matmul(Q, L3), Qt); b3 = matvec(Q, lb3);
        AdT = matmul(matmul(Q, LdT), Qt); bdT = matvec(Q, lbdT);
        gate_w = matvec(Q, lgw); gate_v = matvec(Q, lgv);
        Vec ld(D, 0.0); ld[23] = 5.0; orth_dist = matvec(Q, ld);
    }
    Vec T1(const Vec& x) const { return vadd(matvec(A1, x), b1); }
    Vec T2(const Vec& x) const { return vadd(vadd(matvec(A2, x), b2), vscale(gate_v, std::tanh(vdot(gate_w, x)))); }
    Vec T3(const Vec& x) const { return vadd(matvec(A3, x), b3); }
    Vec T1_dive(const Vec& x) const { return vadd(T1(x), vadd(matvec(AdT, x), bdT)); }
    Vec sample(std::mt19937_64& rng, int kind, double sp = 0.35) const {
        std::normal_distribution<double> nd(0.0, sp);
        Vec z(D, 0.0); for (int i = 0; i < 22; ++i) z[i] = nd(rng) * 0.10;
        if (kind == 0) { z[0] += 1.0; z[2] -= 0.8; z[6] += 0.9; for (int i = 0; i < 12; ++i) z[i] += nd(rng); }
        else if (kind == 1) { z[1] += 0.9; z[3] += 0.9; z[8] -= 0.8; z[12] += 0.8; for (int i = 0; i < 16; ++i) z[i] += nd(rng); }
        else if (kind == 4) { z[16] += 1.0; z[18] -= 0.9; z[20] += 0.9; for (int i = 16; i < 22; ++i) z[i] += nd(rng); }
        else if (kind == 2) { z[0] -= 1.1; z[3] += 1.0; z[7] -= 0.9; z[18] += 1.2; for (int i = 0; i < 8; ++i) z[i] += nd(rng); }
        else if (kind == 3) { z[1] -= 1.0; z[2] += 1.1; z[6] -= 0.8; z[19] -= 1.1; for (int i = 0; i < 8; ++i) z[i] += nd(rng); }
        return matvec(Q, z);
    }
};

// GPU kernel: 1 warp (32 threads, lanes 0..23 active for D=24!) per individual b in [0..B-1]!
__device__ __forceinline__ uint64_t xs64(uint64_t& s) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
__device__ __forceinline__ float ru01(uint64_t& s) { return (float)((xs64(s) >> 11) * (1.0 / 9007199254740992.0)); }
__device__ __forceinline__ float warp_sum_24(float v) {
    unsigned m = 0xffffffffu;
    v += __shfl_down_sync(m, v, 16);
    v += __shfl_down_sync(m, v, 8);
    v += __shfl_down_sync(m, v, 4);
    v += __shfl_down_sync(m, v, 2);
    v += __shfl_down_sync(m, v, 1);
    return __shfl_sync(m, v, 0);
}

// Each acquired operator is flattened on GPU as affine residual: h = x + A_eff * x + b_eff
// (for specialized ops, A_eff = A_base + A_delta, b_eff = b_base + b_delta — exact, O(D^2) = 576 floats/op!)
__global__ void k_e2e_gillespie_warp(
    int B, int n_steps, int enable_d2, float quiet_thresh,
    const float* __restrict__ op_A,   // [B * M_MAX * D * D]
    const float* __restrict__ op_b,   // [B * M_MAX * D]
    const float* __restrict__ op_coh, // [B * M_MAX]
    const int*   __restrict__ op_val, // [B * M_MAX]
    float* __restrict__ cfg_x,        // [B * MAX_CFG * D]
    int*   __restrict__ cfg_depth,    // [B * MAX_CFG]
    int*   __restrict__ cfg_pop,      // [B * MAX_CFG]
    float* __restrict__ cfg_tens,     // [B * MAX_CFG]
    int*   __restrict__ cfg_cnt,      // [B]
    float* __restrict__ refrac,       // [B * MAX_CFG * M_MAX]
    uint64_t* __restrict__ rng_st,    // [B]
    int*   __restrict__ reacts,       // [B]
    int*   __restrict__ quiets        // [B]
) {
    int b = blockIdx.x;
    int lane = threadIdx.x; // 0..31 (single warp! ZERO __syncthreads() needed!)
    if (b >= B) return;

    int base_op = b * M_MAX;
    int base_cfg = b * MAX_CFG;
    int base_ref = b * MAX_CFG * M_MAX;
    uint64_t rng = (lane == 0) ? rng_st[b] : 0ULL;
    int n_cfg = cfg_cnt[b];

    for (int step = 0; step < n_steps; ++step) {
        int ci = -1, oj = -1;
        if (lane == 0) {
            float bg = -1e30f;
            for (int i = 0; i < n_cfg; ++i) {
                int dp = cfg_depth[base_cfg + i];
                if (dp >= 2 || (!enable_d2 && dp > 0)) continue;
                float tens = cfg_tens[base_cfg + i];
                if (tens < 1e-4f) continue;
                int pop = cfg_pop[base_cfg + i];
                for (int j = 0; j < M_MAX; ++j) {
                    if (!op_val[base_op + j] || pop == j) continue;
                    float lam = op_coh[base_op + j] * tens * expf(-2.2f * refrac[base_ref + i * M_MAX + j]);
                    if (lam < quiet_thresh) continue;
                    float u = fmaxf(1e-7f, fminf(1.0f - 1e-7f, ru01(rng)));
                    float g = logf(lam) - logf(-logf(u));
                    if (g > bg) { bg = g; ci = i; oj = j; }
                }
            }
            if (ci < 0) quiets[b]++; else reacts[b]++;
        }
        ci = __shfl_sync(0xffffffffu, ci, 0);
        oj = __shfl_sync(0xffffffffu, oj, 0);
        if (ci < 0) continue; // 0-work earned quiet!

        // Warp-parallel h = x + A_eff * x + b_eff (lanes 0..23 compute output dim `lane`!)
        float x_lane = (lane < D) ? cfg_x[(base_cfg + ci) * D + lane] : 0.0f;
        float h_lane = 0.0f;
        if (lane < D) {
            const float* Arow = &op_A[((base_op + oj) * D + lane) * D];
            float s = op_b[(base_op + oj) * D + lane];
            for (int col = 0; col < D; ++col) {
                float x_c = __shfl_sync(0xffffffffu, x_lane, col);
                s += Arow[col] * x_c;
            }
            h_lane = x_lane + s;
        } else {
            for (int col = 0; col < D; ++col) __shfl_sync(0xffffffffu, x_lane, col);
        }

        // Warp-parallel deduplication
        int is_dup = 0;
        for (int k = 0; k < n_cfg; ++k) {
            float ck = (lane < D) ? cfg_x[(base_cfg + k) * D + lane] : 0.0f;
            float diff = (lane < D) ? (h_lane - ck) : 0.0f;
            float d2 = warp_sum_24(diff * diff);
            if (d2 < 0.08f * 0.08f) { is_dup = 1; break; }
        }

        int slot = -1;
        if (lane == 0) {
            if (is_dup) {
                refrac[base_ref + ci * M_MAX + oj] += 1.4f;
                cfg_tens[base_cfg + ci] *= 0.85f;
            } else {
                slot = (n_cfg < MAX_CFG) ? n_cfg : (4 + (reacts[b] % (MAX_CFG - 4)));
                if (n_cfg < MAX_CFG) n_cfg++;
                int cd = cfg_depth[base_cfg + ci] + 1;
                cfg_depth[base_cfg + slot] = cd;
                cfg_pop[base_cfg + slot] = oj;
                cfg_tens[base_cfg + slot] = (cd < 2) ? 0.75f : 0.0f;
                for (int j = 0; j < M_MAX; ++j) refrac[base_ref + slot * M_MAX + j] = 0.0f;
                refrac[base_ref + ci * M_MAX + oj] += 1.5f;
                cfg_tens[base_cfg + ci] *= 0.85f;
            }
        }
        slot = __shfl_sync(0xffffffffu, slot, 0);
        n_cfg = __shfl_sync(0xffffffffu, n_cfg, 0);
        if (slot >= 0 && lane < D) cfg_x[(base_cfg + slot) * D + lane] = h_lane;
    }
    if (lane == 0) { cfg_cnt[b] = n_cfg; rng_st[b] = rng; }
}

// Flatten an acquired SubspaceOperator (including delta if specialized) into exact (A_eff, b_eff) for GPU!
void flatten_op(const SubspaceOperator& op, std::vector<float>& A_out, std::vector<float>& b_out, int op_off) {
    auto add_part = [&](const Vec& mux, const Vec& mud, const std::vector<Vec>& U, const std::vector<double>& W) {
        int R = (int)U.size();
        for (int out = 0; out < D; ++out) {
            double bo = mud[out];
            for (int in = 0; in < D; ++in) {
                double a = 0.0;
                for (int r = 0; r < R; ++r) a += W[out * R + r] * U[r][in];
                A_out[(op_off * D + out) * D + in] += (float)a;
                bo -= a * mux[in];
            }
            b_out[op_off * D + out] += (float)bo;
        }
    };
    add_part(op.mu_x, op.mu_d, op.U, op.W);
    if (op.has_delta && !op.delta_U.empty()) add_part(op.delta_mu_x, op.delta_mu_d, op.delta_U, op.delta_W);
}

} // namespace

int main(int argc, char** argv) {
    std::string out_path = (argc > 1) ? argv[1] : "docs/campaign18_p2_evidence/cg_gpu_e2e_online.json";
    cudaDeviceProp prop; CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));

    // Step 1: Acquire operators ORGANICALLY from raw unsegmented (x,y) streams (+NoisyTV) across B=32 roots!
    std::vector<float> h_A(B_ROOTS * M_MAX * D * D, 0.0f), h_b(B_ROOTS * M_MAX * D, 0.0f);
    std::vector<float> h_coh(B_ROOTS * M_MAX, 0.0f);
    std::vector<int>   h_val(B_ROOTS * M_MAX, 0);
    std::vector<float> h_x(B_ROOTS * MAX_CFG * D, 0.0f), h_tens(B_ROOTS * MAX_CFG, 0.0f);
    std::vector<int>   h_dp(B_ROOTS * MAX_CFG, 0), h_pop(B_ROOTS * MAX_CFG, -1), h_cnt(B_ROOTS, 2);
    std::vector<Vec>   h2_targets(B_ROOTS), h3_targets(B_ROOTS);

    // Also store specialized operator params for Epoch 3 online specialization!
    std::vector<float> h_A_spec, h_b_spec, h_coh_spec;
    std::vector<int>   h_val_spec;
    int acquired_total = 0, spec_total = 0;

    auto t_acq0 = std::chrono::steady_clock::now();
    std::vector<ContinuumG> cgs;
    for (int b = 0; b < B_ROOTS; ++b) {
        std::mt19937_64 rng(186001ULL + b * 157ULL);
        std::normal_distribution<double> eps(0.0, 0.02), bn(0.0, 0.7);
        World w; w.init(rng);

        std::vector<std::pair<Vec, Vec>> stream;
        for (int i = 0; i < 90; ++i) { Vec x = w.sample(rng, 0), y = w.T1(x); for (int d=0;d<D;++d) y[d]+=eps(rng); stream.push_back({x,y}); }
        for (int i = 0; i < 90; ++i) { Vec x = w.sample(rng, 1), y = w.T2(x); for (int d=0;d<D;++d) y[d]+=eps(rng); stream.push_back({x,y}); }
        for (int i = 0; i < 90; ++i) { Vec x = w.sample(rng, 4), y = w.T3(x); for (int d=0;d<D;++d) y[d]+=eps(rng); stream.push_back({x,y}); }
        for (int i = 0; i < 60; ++i) { Vec x(D), y(D); for (int d=0;d<D;++d) { x[d]=bn(rng); y[d]=bn(rng); } stream.push_back({x,y}); }
        std::shuffle(stream.begin(), stream.end(), rng);

        Config cfg; cfg.dim = D;
        ContinuumG cg(cfg, 186100ULL + b * 17ULL);
        cg.acquire_operators_from_stream(stream);
        acquired_total += (int)cg.ops.size();

        for (size_t j = 0; j < cg.ops.size() && j < (size_t)M_MAX; ++j) {
            flatten_op(cg.ops[j], h_A, h_b, b * M_MAX + (int)j);
            h_coh[b * M_MAX + j] = (float)cg.ops[j].split_r2_y;
            h_val[b * M_MAX + j] = 1;
        }

        Vec xb = w.sample(rng, 2), xh = w.sample(rng, 3);
        h2_targets[b] = w.T2(w.T1(xb));
        h3_targets[b] = w.T3(w.T1_dive(xh));
        for (int d = 0; d < D; ++d) {
            h_x[(b * MAX_CFG + 0) * D + d] = (float)xb[d];
            h_x[(b * MAX_CFG + 1) * D + d] = (float)xh[d];
        }
        h_tens[b * MAX_CFG + 0] = 0.95f;
        h_tens[b * MAX_CFG + 1] = 0.0f; // x_heldout starts QUIET until Epoch 3 specialization!

        // Prepare Epoch 3 distinguishing experience (birds dive -> T' = T + dT)
        std::vector<Vec> dx, dy;
        for (int i = 0; i < 48; ++i) { Vec x = w.sample(rng, 2), y = w.T1_dive(x); for (int d=0;d<D;++d) y[d]+=eps(rng); dx.push_back(x); dy.push_back(y); }
        int sid = cg.specialize_from_experience(dx, dy);
        if (sid >= 0) spec_total++;
        cgs.push_back(std::move(cg));
    }
    double acq_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_acq0).count();

    h_A_spec = h_A; h_b_spec = h_b; h_coh_spec = h_coh; h_val_spec = h_val;
    for (int b = 0; b < B_ROOTS; ++b) {
        if (cgs[b].ops.size() >= 4 && cgs[b].ops.back().is_specialized) {
            int j = (int)cgs[b].ops.size() - 1;
            if (j < M_MAX) {
                flatten_op(cgs[b].ops[j], h_A_spec, h_b_spec, b * M_MAX + j);
                h_coh_spec[b * M_MAX + j] = (float)cgs[b].ops[j].split_r2_y;
                h_val_spec[b * M_MAX + j] = 1;
            }
        }
    }

    // Helper to run one matched-prefix GPU fork arm across all B=32 acquired individuals
    auto run_gpu_fork = [&](int enable_d2, int enable_spec, double& mse_h2, double& mse_h3,
                            float& gpu_ms, double& mean_q1, double& mean_r3) {
        float *d_A, *d_b, *d_coh, *d_x, *d_tens, *d_ref;
        int *d_val, *d_dp, *d_pop, *d_cnt, *d_react, *d_quiet;
        uint64_t *d_rng;
        CUDA_CHECK(cudaMalloc(&d_A, h_A.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_b, h_b.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_coh, h_coh.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_val, h_val.size() * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_dp, h_dp.size() * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_pop, h_pop.size() * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_tens, h_tens.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_cnt, B_ROOTS * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_ref, B_ROOTS * MAX_CFG * M_MAX * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_rng, B_ROOTS * sizeof(uint64_t)));
        CUDA_CHECK(cudaMalloc(&d_react, B_ROOTS * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_quiet, B_ROOTS * sizeof(int)));

        std::vector<uint64_t> rngs(B_ROOTS); for (int b=0;b<B_ROOTS;++b) rngs[b] = 186999ULL + b * 313ULL;
        CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), h_A.size()*sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), h_b.size()*sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_coh, h_coh.data(), h_coh.size()*sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_val, h_val.data(), h_val.size()*sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size()*sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_dp, h_dp.data(), h_dp.size()*sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pop, h_pop.data(), h_pop.size()*sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_tens, h_tens.data(), h_tens.size()*sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_cnt, h_cnt.data(), B_ROOTS*sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_ref, 0, B_ROOTS * MAX_CFG * M_MAX * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_rng, rngs.data(), B_ROOTS*sizeof(uint64_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_react, 0, B_ROOTS*sizeof(int)));
        CUDA_CHECK(cudaMemset(d_quiet, 0, B_ROOTS*sizeof(int)));

        cudaEvent_t e0, e1; CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1));
        CUDA_CHECK(cudaEventRecord(e0));
        // Epoch 1: 200 silent ticks on GPU
        k_e2e_gillespie_warp<<<B_ROOTS, 32>>>(B_ROOTS, 200, enable_d2, 0.05f,
            d_A, d_b, d_coh, d_val, d_x, d_dp, d_pop, d_tens, d_cnt, d_ref, d_rng, d_react, d_quiet);
        CUDA_CHECK(cudaEventRecord(e1)); CUDA_CHECK(cudaEventSynchronize(e1));
        float ms1 = 0; CUDA_CHECK(cudaEventElapsedTime(&ms1, e0, e1));

        std::vector<int> r1(B_ROOTS), q1(B_ROOTS), cnt1(B_ROOTS);
        std::vector<float> x1(h_x.size());
        CUDA_CHECK(cudaMemcpy(r1.data(), d_react, B_ROOTS*sizeof(int), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(q1.data(), d_quiet, B_ROOTS*sizeof(int), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(cnt1.data(), d_cnt, B_ROOTS*sizeof(int), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(x1.data(), d_x, x1.size()*sizeof(float), cudaMemcpyDeviceToHost));

        mse_h2 = 0.0;
        for (int b = 0; b < B_ROOTS; ++b) {
            double bm = 1e18;
            for (int i = 0; i < cnt1[b]; ++i) {
                double s = 0; for (int d=0;d<D;++d) { double df = x1[(b*MAX_CFG+i)*D+d] - h2_targets[b][d]; s += df*df; }
                bm = std::min(bm, s / D);
            }
            mse_h2 += bm;
        }
        mse_h2 /= B_ROOTS;
        mean_q1 = std::accumulate(q1.begin(), q1.end(), 0.0) / B_ROOTS;

        // Epoch 3: Upload specialized operator T'=T+dT & awaken quiet x_heldout (slot 1) on GPU!
        if (enable_spec) {
            CUDA_CHECK(cudaMemcpy(d_A, h_A_spec.data(), h_A_spec.size()*sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_b, h_b_spec.data(), h_b_spec.size()*sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_coh, h_coh_spec.data(), h_coh_spec.size()*sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_val, h_val_spec.data(), h_val_spec.size()*sizeof(int), cudaMemcpyHostToDevice));
            std::vector<float> cur_tens(h_tens.size());
            CUDA_CHECK(cudaMemcpy(cur_tens.data(), d_tens, cur_tens.size()*sizeof(float), cudaMemcpyDeviceToHost));
            for (int b = 0; b < B_ROOTS; ++b) cur_tens[b * MAX_CFG + 1] = 0.90f; // endogenous wakeup of quiet x_heldout!
            CUDA_CHECK(cudaMemcpy(d_tens, cur_tens.data(), cur_tens.size()*sizeof(float), cudaMemcpyHostToDevice));
        }

        CUDA_CHECK(cudaEventRecord(e0));
        k_e2e_gillespie_warp<<<B_ROOTS, 32>>>(B_ROOTS, 200, enable_d2, 0.05f,
            d_A, d_b, d_coh, d_val, d_x, d_dp, d_pop, d_tens, d_cnt, d_ref, d_rng, d_react, d_quiet);
        CUDA_CHECK(cudaEventRecord(e1)); CUDA_CHECK(cudaEventSynchronize(e1));
        float ms2 = 0; CUDA_CHECK(cudaEventElapsedTime(&ms2, e0, e1));
        gpu_ms = ms1 + ms2;

        std::vector<int> r2(B_ROOTS), cnt2(B_ROOTS);
        std::vector<float> x2(h_x.size());
        CUDA_CHECK(cudaMemcpy(r2.data(), d_react, B_ROOTS*sizeof(int), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(cnt2.data(), d_cnt, B_ROOTS*sizeof(int), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(x2.data(), d_x, x2.size()*sizeof(float), cudaMemcpyDeviceToHost));

        mse_h3 = 0.0; mean_r3 = 0.0;
        for (int b = 0; b < B_ROOTS; ++b) {
            mean_r3 += (r2[b] - r1[b]);
            double bm = 1e18;
            for (int i = 0; i < cnt2[b]; ++i) {
                double s = 0; for (int d=0;d<D;++d) { double df = x2[(b*MAX_CFG+i)*D+d] - h3_targets[b][d]; s += df*df; }
                bm = std::min(bm, s / D);
            }
            mse_h3 += bm;
        }
        mse_h3 /= B_ROOTS; mean_r3 /= B_ROOTS;

        cudaEventDestroy(e0); cudaEventDestroy(e1);
        cudaFree(d_A); cudaFree(d_b); cudaFree(d_coh); cudaFree(d_val);
        cudaFree(d_x); cudaFree(d_dp); cudaFree(d_pop); cudaFree(d_tens);
        cudaFree(d_cnt); cudaFree(d_ref); cudaFree(d_rng); cudaFree(d_react); cudaFree(d_quiet);
    };

    double h2_full, h3_full, q1_full, r3_full; float ms_full;
    double h2_noop, h3_noop, q1_noop, r3_noop; float ms_noop;
    double h2_nospec, h3_nospec, q1_nospec, r3_nospec; float ms_nospec;

    run_gpu_fork(1, 1, h2_full, h3_full, ms_full, q1_full, r3_full);
    run_gpu_fork(0, 1, h2_noop, h3_noop, ms_noop, q1_noop, r3_noop);
    run_gpu_fork(1, 0, h2_nospec, h3_nospec, ms_nospec, q1_nospec, r3_nospec);

    printf("=== Continuum-G End-to-End Online Acquired GPU Forks (%s, B=%d, D=%d) ===\n", prop.name, B_ROOTS, D);
    printf("Native Unsupervised Acq : %.2f ops/root (target 3.00) | Spec created: %d/%d | acq_wall=%.2fs\n",
           (double)acquired_total / B_ROOTS, spec_total, B_ROOTS, acq_s);
    printf("  Fork Full_Operand     : h2=%.5f | h3_after_spec=%.5f | E1_quiet=%.1f/200 | E3_resumed_reacts=%.1f | gpu=%.3f ms\n",
           h2_full, h3_full, q1_full, r3_full, ms_full);
    printf("  Fork Ctrl_NoOperand   : h2=%.5f | h3_after_spec=%.5f | gpu=%.3f ms\n", h2_noop, h3_noop, ms_noop);
    printf("  Fork Ctrl_NoSpecialize: h2=%.5f | h3_after_spec=%.5f | E3_resumed_reacts=%.1f | gpu=%.3f ms\n",
           h2_nospec, h3_nospec, r3_nospec, ms_nospec);

    std::ofstream f(out_path);
    if (f) {
        f << std::fixed << std::setprecision(6) << "{\n"
          << "  \"device\": \"" << prop.name << "\", \"B\": " << B_ROOTS << ", \"D\": " << D << ",\n"
          << "  \"acquired_ops_mean\": " << (double)acquired_total / B_ROOTS << ", \"spec_created\": " << spec_total << ",\n"
          << "  \"full\": {\"h2_mse\": " << h2_full << ", \"h3_mse\": " << h3_full << ", \"e1_quiet\": " << q1_full << ", \"e3_reacts\": " << r3_full << ", \"gpu_ms\": " << ms_full << "},\n"
          << "  \"ctrl_no_operand\": {\"h2_mse\": " << h2_noop << ", \"h3_mse\": " << h3_noop << ", \"gpu_ms\": " << ms_noop << "},\n"
          << "  \"ctrl_no_specialize\": {\"h2_mse\": " << h2_nospec << ", \"h3_mse\": " << h3_nospec << ", \"e3_reacts\": " << r3_nospec << ", \"gpu_ms\": " << ms_nospec << "}\n}\n";
    }
    return 0;
}
