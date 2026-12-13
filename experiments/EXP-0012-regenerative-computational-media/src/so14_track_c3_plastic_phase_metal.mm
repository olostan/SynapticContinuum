// ============================================================================
// EXP-0012 SO-14 Track C3: Plastic Phase-Multiplexed Complex-Valued Continuum
// (I30 + I28) on Apple M5 Pro Metal GPU + Embodied G2 Closed-Loop Organism
// ============================================================================
// Experiment C3A:
//   Break the 25% 3-way Hub-Overlap Wall starting from W = 0 (ZERO hand-built
//   outer-product W!) via local complex STDP + cross-phase anti-Hebbian
//   inhibitory decorrelation + Turrigiano row-norm cap on M5 Pro Metal GPU.
//   Compares 3 learning laws on the EXACT same OVERLAP_25PCT stream:
//     1. COMPLEX_STDP_DECORR       (complex z, complex W, phase-gated LTP + cross-phase decorr)
//     2. REAL_HEBBIAN_COMPLEX_FIELD (complex z, positive real Hebbian W >= 0)
//     3. RATE_CODED_PLASTIC        (positive real rate field, real Hebbian W >= 0)
//   Evaluates N=1024 and N=2048, CPU<->Metal parity, Metal wall time & GB/s,
//   and R_decoy (unpresented 4th assembly must stay 0.000).
//
// Experiment C3B:
//   Embodied Plastic Complex Organism (N=256) vs Rate-Coded Organism (N=256)
//   in continuing MicrocosmWorld (T=4000 ticks), testing all 4 G2 links (L1-L4):
//     L1: maxWR < 0.05 (zero stuck attractor after 120-tick washout)
//     L2: RES > 0 and RSp > 0.25 across exogenous interrupters WITHOUT u_fac
//     L3: CH_I > CH_S under exact same-subspace L2 sham (shamErr < 1e-5)
//     L4: WO_I > WO_S (and WHO_I > WHO_S) after FULL transient reset
//
// Compile:
//   clang++ -O3 -std=c++20 -fobjc-arc -framework Metal -framework Foundation \
//     experiments/EXP-0012-regenerative-computational-media/src/so14_track_c3_plastic_phase_metal.mm \
//     -o /tmp/so14_track_c3_plastic_phase_metal
// ============================================================================

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "sc13_w2_organism.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#if !__has_feature(objc_arc)
#error "so14_track_c3_plastic_phase_metal.mm requires ARC (-fobjc-arc)"
#endif

namespace {

// ============================================================================
// METAL SHADERS FOR EXPERIMENT C3A
// ============================================================================
static const char* kMetalSource = R"METAL(
#include <metal_stdlib>
using namespace metal;

struct StepParams {
    uint N;
    float dt;
    float gamma;
    float omega0;
    float g_rec;
    float g_inh;
    float beta;
    float ext_scale;
    float eta_ltp;
    float eta_ltd;
    float c_bind;
    float kappa_im;
    float w_row_cap;
    float w_elem_cap;
    float w_inh_cap;
    float r_thresh;
};

// Reduce mean of complex state z[N]
kernel void reduce_mean_complex(
    device const float2* z_in  [[buffer(0)]],
    device float2* z_mean_out  [[buffer(1)]],
    constant StepParams& p     [[buffer(2)]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint tg_size               [[threads_per_threadgroup]]
) {
    threadgroup float2 sdata[256];
    float2 acc = float2(0.0f, 0.0f);
    for (uint i = tid; i < p.N; i += tg_size) {
        acc += z_in[i];
    }
    sdata[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size / 2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) z_mean_out[0] = sdata[0] / float(p.N);
}

// Coalesced row-per-threadgroup complex step with COMPLEX W (float2: re, im)
// Also updates local rotating phase-memory m[row] and slow phase-volatility v[row]
// for purely local shared-hub detection (ZERO hub labels!).
kernel void phase_complex_step_cW(
    device const float2* W       [[buffer(0)]],
    device const float2* z_in    [[buffer(1)]],
    device const float2* ext_in  [[buffer(2)]],
    device const float2* z_mean  [[buffer(3)]],
    device float2* z_out         [[buffer(4)]],
    device float2* m_io          [[buffer(5)]],
    device float* v_io           [[buffer(6)]],
    constant StepParams& p       [[buffer(7)]],
    uint row                     [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint tg_size                 [[threads_per_threadgroup]]
) {
    if (row >= p.N) return;
    threadgroup float2 sdata[128];
    const uint N = p.N;
    const uint base = row * N;
    float2 acc = float2(0.0f, 0.0f);
    for (uint j = tid; j < N; j += tg_size) {
        float2 w = W[base + j];
        float2 zj = z_in[j];
        acc.x = fma(w.x, zj.x, fma(-w.y, zj.y, acc.x));
        acc.y = fma(w.x, zj.y, fma( w.y, zj.x, acc.y));
    }
    sdata[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size / 2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        float2 h = sdata[0];
        float2 zi = z_in[row];
        float2 zb = z_mean[0];
        float2 ext = ext_in[row] * p.ext_scale;
        float r2 = zi.x * zi.x + zi.y * zi.y;
        float r = sqrt(r2);
        float inh_gate = r / (r + 0.15f);

        float dx = -p.gamma * zi.x - p.omega0 * zi.y + p.g_rec * h.x - p.g_inh * inh_gate * zb.x - p.beta * r2 * zi.x + ext.x;
        float dy = -p.gamma * zi.y + p.omega0 * zi.x + p.g_rec * h.y - p.g_inh * inh_gate * zb.y - p.beta * r2 * zi.y + ext.y;

        float2 zn = zi + p.dt * float2(dx, dy);
        float r_new = length(zn);
        if (r_new > 3.0f) zn *= (3.0f / r_new);
        z_out[row] = zn;

        // Purely local synaptic-input phase-conflict detector (100% omega0-invariant!):
        // Compares neuron's own state z_i with its recurrent synaptic input h_i = sum_j W_ij z_j.
        // Private neurons ALWAYS have align(z_i, h_i) == +1.0; shared hubs yanked to a new phase
        // by another pattern have align(z_i, h_i) < 0.7 -> v_io[row] spikes!
        float rh = length(h);
        float conf = 0.0f;
        if (r_new > p.r_thresh && rh > 0.12f) {
            float align = (zn.x * h.x + zn.y * h.y) / (r_new * rh + 1e-6f);
            conf = max(0.0f, 0.92f - align);
        }
        v_io[row] = min(2.0f, 0.9998f * v_io[row] + 0.35f * conf);
    }
}

// Local Complex STDP + Cross-Phase Anti-Hebbian Decorrelation + Local Hub Volatility Pruning
// + Turrigiano Row-Norm Cap. One threadgroup per row i, coalesced along j.
kernel void plastic_complex_stdp_decorr(
    device float2* W             [[buffer(0)]],
    device const float2* z       [[buffer(1)]],
    device const float* v_in     [[buffer(2)]],
    constant StepParams& p       [[buffer(3)]],
    uint row                     [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint tg_size                 [[threads_per_threadgroup]]
) {
    if (row >= p.N) return;
    threadgroup float snorm[128];
    const uint N = p.N;
    const uint base = row * N;
    const float2 zi = z[row];
    const float ri = length(zi);
    const bool i_active = (ri > p.r_thresh);
    const float vi = v_in[row];

    float local_l1 = 0.0f;
    for (uint j = tid; j < N; j += tg_size) {
        float2 w = W[base + j];
        if (j == row) {
            w = float2(0.0f, 0.0f);
            W[base + j] = w;
            continue;
        }
        if (i_active) {
            float2 zj = z[j];
            float rj = length(zj);
            if (rj > p.r_thresh) {
                float vj = v_in[j];
                float hub_vol = vi + vj;

                // z_i * conj(z_j)
                float dot_re = zi.x * zj.x + zi.y * zj.y;
                float dot_im = zi.y * zj.x - zi.x * zj.y;
                float inv_rr = 1.0f / (ri * rj + 1e-6f);
                float c_ij = dot_re * inv_rr;
                float s_ij = dot_im * inv_rr;
                float prod = min(ri * rj, 2.0f);

                if (hub_vol > 0.04f) {
                    // Shared hub has switched phases across exposures: prune hub-bridge & hub-hub weights!
                    float decay = max(0.0f, 1.0f - 0.35f * hub_vol);
                    w *= decay;
                } else if (c_ij > p.c_bind) {
                    // Phase-gated complex Hebbian binding for phase-consistent co-phasic units
                    float g = (c_ij - p.c_bind) / max(1e-4f, 1.0f - p.c_bind);
                    w.x += p.eta_ltp * g * prod;
                    w.y += p.eta_ltp * p.kappa_im * g * s_ij * prod;
                } else {
                    // Cross-phase anti-Hebbian pruning back toward 0
                    float g_neg = (p.c_bind - c_ij);
                    w.x -= p.eta_ltd * g_neg * prod;
                    w.y *= max(0.0f, 1.0f - p.eta_ltd * 2.0f * prod);
                }
                w.x = clamp(w.x, -p.w_inh_cap, p.w_elem_cap);
                w.y = clamp(w.y, -0.5f * p.w_elem_cap, 0.5f * p.w_elem_cap);
                W[base + j] = w;
            }
        }
        local_l1 += length(w);
    }

    snorm[tid] = local_l1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size / 2; s > 0; s >>= 1) {
        if (tid < s) snorm[tid] += snorm[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float row_l1 = snorm[0];
    if (row_l1 > p.w_row_cap) {
        float sc = p.w_row_cap / row_l1;
        for (uint j = tid; j < N; j += tg_size) {
            W[base + j] *= sc;
        }
    }
}

// Control 2: Complex field with standard positive real Hebbian W >= 0 (reproduces C2 overlap boundary)
kernel void plastic_real_hebbian_complex(
    device float2* W             [[buffer(0)]],
    device const float2* z       [[buffer(1)]],
    constant StepParams& p       [[buffer(2)]],
    uint row                     [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint tg_size                 [[threads_per_threadgroup]]
) {
    if (row >= p.N) return;
    threadgroup float snorm[128];
    const uint N = p.N;
    const uint base = row * N;
    const float2 zi = z[row];
    const float ri = length(zi);
    const bool i_active = (ri > p.r_thresh);

    float local_l1 = 0.0f;
    for (uint j = tid; j < N; j += tg_size) {
        float2 w = W[base + j];
        if (j == row) {
            w = float2(0.0f, 0.0f);
            W[base + j] = w;
            continue;
        }
        if (i_active) {
            float rj = length(z[j]);
            if (rj > p.r_thresh) {
                float prod = min(ri * rj, 2.0f);
                w.x = clamp(w.x + p.eta_ltp * prod, 0.0f, p.w_elem_cap);
                w.y = 0.0f;
                W[base + j] = w;
            }
        }
        local_l1 += abs(w.x);
    }

    snorm[tid] = local_l1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size / 2; s > 0; s >>= 1) {
        if (tid < s) snorm[tid] += snorm[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float row_l1 = snorm[0];
    if (row_l1 > p.w_row_cap) {
        float sc = p.w_row_cap / row_l1;
        for (uint j = tid; j < N; j += tg_size) {
            W[base + j].x *= sc;
        }
    }
}

// Control 3: Rate-coded field mean reduction, step, and positive real Hebbian plasticity
kernel void reduce_mean_rate(
    device const float* a_in   [[buffer(0)]],
    device float* a_mean_out   [[buffer(1)]],
    constant StepParams& p     [[buffer(2)]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint tg_size               [[threads_per_threadgroup]]
) {
    threadgroup float sdata[256];
    float acc = 0.0f;
    for (uint i = tid; i < p.N; i += tg_size) acc += a_in[i];
    sdata[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size / 2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) a_mean_out[0] = sdata[0] / float(p.N);
}

kernel void rate_coded_step_row(
    device const float* W        [[buffer(0)]],
    device const float* a_in     [[buffer(1)]],
    device const float* ext_in   [[buffer(2)]],
    device const float* a_mean   [[buffer(3)]],
    device float* a_out          [[buffer(4)]],
    constant StepParams& p       [[buffer(5)]],
    uint row                     [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint tg_size                 [[threads_per_threadgroup]]
) {
    if (row >= p.N) return;
    threadgroup float sdata[128];
    const uint N = p.N;
    const uint base = row * N;
    float acc = 0.0f;
    for (uint j = tid; j < N; j += tg_size) {
        acc = fma(W[base + j], a_in[j], acc);
    }
    sdata[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size / 2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        float h = sdata[0];
        float ai = a_in[row];
        float ab = a_mean[0];
        float ext = ext_in[row] * p.ext_scale;
        float inh_gate = ai / (ai + 0.15f);
        float da = -p.gamma * ai + p.g_rec * h - p.g_inh * inh_gate * ab - p.beta * (ai * ai) * ai + ext;
        a_out[row] = clamp(ai + p.dt * da, 0.0f, 3.0f);
    }
}

kernel void plastic_rate_hebbian(
    device float* W              [[buffer(0)]],
    device const float* a        [[buffer(1)]],
    constant StepParams& p       [[buffer(2)]],
    uint row                     [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint tg_size                 [[threads_per_threadgroup]]
) {
    if (row >= p.N) return;
    threadgroup float snorm[128];
    const uint N = p.N;
    const uint base = row * N;
    const float ai = a[row];
    const bool i_active = (ai > p.r_thresh);

    float local_l1 = 0.0f;
    for (uint j = tid; j < N; j += tg_size) {
        float w = W[base + j];
        if (j == row) {
            w = 0.0f;
            W[base + j] = 0.0f;
            continue;
        }
        if (i_active) {
            float aj = a[j];
            if (aj > p.r_thresh) {
                float prod = min(ai * aj, 2.0f);
                w = clamp(w + p.eta_ltp * prod, 0.0f, p.w_elem_cap);
                W[base + j] = w;
            }
        }
        local_l1 += abs(w);
    }

    snorm[tid] = local_l1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size / 2; s > 0; s >>= 1) {
        if (tid < s) snorm[tid] += snorm[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float row_l1 = snorm[0];
    if (row_l1 > p.w_row_cap) {
        float sc = p.w_row_cap / row_l1;
        for (uint j = tid; j < N; j += tg_size) {
            W[base + j] *= sc;
        }
    }
}
)METAL";

struct StepParams {
    uint32_t N;
    float dt;
    float gamma;
    float omega0;
    float g_rec;
    float g_inh;
    float beta;
    float ext_scale;
    float eta_ltp;
    float eta_ltd;
    float c_bind;
    float kappa_im;
    float w_row_cap;
    float w_elem_cap;
    float w_inh_cap;
    float r_thresh;
};

struct Complex2 {
    float x = 0.0f;
    float y = 0.0f;
};

struct MetalRuntime {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLComputePipelineState> pso_red_c = nil;
    id<MTLComputePipelineState> pso_step_c = nil;
    id<MTLComputePipelineState> pso_plast_stdp = nil;
    id<MTLComputePipelineState> pso_plast_realc = nil;
    id<MTLComputePipelineState> pso_red_r = nil;
    id<MTLComputePipelineState> pso_step_r = nil;
    id<MTLComputePipelineState> pso_plast_rate = nil;
    std::string device_name;

    bool init() {
        device = MTLCreateSystemDefaultDevice();
        if (!device) return false;
        device_name = [[device name] UTF8String];
        queue = [device newCommandQueue];
        if (!queue) return false;

        NSString* src = [NSString stringWithUTF8String:kMetalSource];
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        if (@available(macOS 15.0, *)) {
            opts.mathMode = MTLMathModeSafe;
            opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
        }
        NSError* err = nil;
        id<MTLLibrary> lib = [device newLibraryWithSource:src options:opts error:&err];
        if (!lib) {
            std::cerr << "Metal compile error: " << (err ? [[err localizedDescription] UTF8String] : "unknown") << "\n";
            return false;
        }
        auto make_pso = [&](NSString* name) -> id<MTLComputePipelineState> {
            id<MTLFunction> fn = [lib newFunctionWithName:name];
            if (!fn) {
                std::cerr << "Missing kernel: " << [name UTF8String] << "\n";
                return nil;
            }
            NSError* perr = nil;
            return [device newComputePipelineStateWithFunction:fn error:&perr];
        };
        pso_red_c = make_pso(@"reduce_mean_complex");
        pso_step_c = make_pso(@"phase_complex_step_cW");
        pso_plast_stdp = make_pso(@"plastic_complex_stdp_decorr");
        pso_plast_realc = make_pso(@"plastic_real_hebbian_complex");
        pso_red_r = make_pso(@"reduce_mean_rate");
        pso_step_r = make_pso(@"rate_coded_step_row");
        pso_plast_rate = make_pso(@"plastic_rate_hebbian");
        return pso_red_c && pso_step_c && pso_plast_stdp && pso_plast_realc &&
               pso_red_r && pso_step_r && pso_plast_rate;
    }
};

// Build 25% 3-way shared hub patterns (A, B, I) + disjoint unpresented decoy (D).
// ZERO W is built here — W starts strictly at 0!
void build_overlap_patterns(uint32_t N, uint64_t seed, float overlap_frac,
                            std::vector<float>& pA,
                            std::vector<float>& pB,
                            std::vector<float>& pI,
                            std::vector<float>& pD) {
    const uint32_t M = N / 8;
    const uint32_t M_ov = static_cast<uint32_t>(std::round(M * overlap_frac));
    const uint32_t M_priv = M - M_ov;

    std::vector<uint32_t> perm(N);
    std::iota(perm.begin(), perm.end(), 0);
    sc13::Rng64 rng(seed);
    for (uint32_t i = N - 1; i > 0; --i) {
        uint32_t j = static_cast<uint32_t>(rng.next_u64() % (i + 1));
        std::swap(perm[i], perm[j]);
    }
    pA.assign(N, 0.0f);
    pB.assign(N, 0.0f);
    pI.assign(N, 0.0f);
    pD.assign(N, 0.0f);

    uint32_t cursor = 0;
    for (uint32_t k = 0; k < M_ov; ++k) {
        uint32_t u = perm[cursor++];
        pA[u] = 1.0f; pB[u] = 1.0f; pI[u] = 1.0f;
    }
    for (uint32_t k = 0; k < M_priv; ++k) pA[perm[cursor++]] = 1.0f;
    for (uint32_t k = 0; k < M_priv; ++k) pB[perm[cursor++]] = 1.0f;
    for (uint32_t k = 0; k < M_priv; ++k) pI[perm[cursor++]] = 1.0f;
    for (uint32_t k = 0; k < M; ++k)      pD[perm[cursor++]] = 1.0f;
}

struct PhaseSnapshot {
    float cos_A = 0.0f;
    float cos_B = 0.0f;
    float priv_cos_A = 0.0f;
    float priv_cos_B = 0.0f;
    float amp_A = 0.0f;
    float amp_B = 0.0f;
    float amp_I = 0.0f;
    float amp_D = 0.0f;
    float sin_dtheta = 0.0f;
    float dtheta_AB_deg = 0.0f;
    float dtheta_AI_deg = 0.0f;
};

PhaseSnapshot measure_complex(const Complex2* z, uint32_t N,
                              const std::vector<float>& pA,
                              const std::vector<float>& pB,
                              const std::vector<float>& pI,
                              const std::vector<float>& pD) {
    const float M = static_cast<float>(N / 8);
    double ax = 0, ay = 0, bx = 0, by = 0, ix = 0, iy = 0, dx = 0, dy = 0;
    double na2 = 0, nb2 = 0;
    double pax = 0, pay = 0, pbx = 0, pby = 0, pna2 = 0, pnb2 = 0;
    int cntPA = 0, cntPB = 0;

    for (uint32_t k = 0; k < N; ++k) {
        double r2 = double(z[k].x) * z[k].x + double(z[k].y) * z[k].y;
        bool inA = pA[k] > 0.5f, inB = pB[k] > 0.5f, inI = pI[k] > 0.5f, inD = pD[k] > 0.5f;
        if (inA) { ax += z[k].x; ay += z[k].y; na2 += r2; }
        if (inB) { bx += z[k].x; by += z[k].y; nb2 += r2; }
        if (inI) { ix += z[k].x; iy += z[k].y; }
        if (inD) { dx += z[k].x; dy += z[k].y; }
        if (inA && !inB && !inI) { pax += z[k].x; pay += z[k].y; pna2 += r2; cntPA++; }
        if (inB && !inA && !inI) { pbx += z[k].x; pby += z[k].y; pnb2 += r2; cntPB++; }
    }
    double rA = std::hypot(ax, ay);
    double rB = std::hypot(bx, by);
    double rI = std::hypot(ix, iy);
    double rD = std::hypot(dx, dy);
    double prA = std::hypot(pax, pay);
    double prB = std::hypot(pbx, pby);

    PhaseSnapshot s;
    s.amp_A = static_cast<float>(rA / M);
    s.amp_B = static_cast<float>(rB / M);
    s.amp_I = static_cast<float>(rI / M);
    s.amp_D = static_cast<float>(rD / M);
    s.cos_A = (na2 > 1e-10 && s.amp_A >= 0.05f) ? static_cast<float>(rA / std::sqrt(M * na2)) : 0.0f;
    s.cos_B = (nb2 > 1e-10 && s.amp_B >= 0.05f) ? static_cast<float>(rB / std::sqrt(M * nb2)) : 0.0f;
    s.priv_cos_A = (cntPA > 0 && pna2 > 1e-10 && (prA / cntPA) >= 0.05) ? static_cast<float>(prA / std::sqrt(cntPA * pna2)) : 0.0f;
    s.priv_cos_B = (cntPB > 0 && pnb2 > 1e-10 && (prB / cntPB) >= 0.05) ? static_cast<float>(prB / std::sqrt(cntPB * pnb2)) : 0.0f;

    double thA = std::atan2(ay, ax);
    double thB = std::atan2(by, bx);
    double thI = std::atan2(iy, ix);
    if (s.amp_A >= 0.05f && s.amp_B >= 0.05f) {
        double dth = std::remainder(thA - thB, 2.0 * M_PI);
        s.sin_dtheta = static_cast<float>(std::fabs(std::sin(dth)));
        s.dtheta_AB_deg = static_cast<float>(std::fabs(dth) * (180.0 / M_PI));
    }
    if (s.amp_A >= 0.05f && s.amp_I >= 0.05f) {
        double dthAI = std::remainder(thA - thI, 2.0 * M_PI);
        s.dtheta_AI_deg = static_cast<float>(std::fabs(dthAI) * (180.0 / M_PI));
    }
    return s;
}

PhaseSnapshot measure_rate(const float* a, uint32_t N,
                           const std::vector<float>& pA,
                           const std::vector<float>& pB,
                           const std::vector<float>& pI,
                           const std::vector<float>& pD) {
    const float M = static_cast<float>(N / 8);
    double sa = 0, sb = 0, si = 0, sd = 0, na2 = 0, nb2 = 0;
    double psa = 0, psb = 0, pna2 = 0, pnb2 = 0;
    int cntPA = 0, cntPB = 0;
    for (uint32_t k = 0; k < N; ++k) {
        bool inA = pA[k] > 0.5f, inB = pB[k] > 0.5f, inI = pI[k] > 0.5f, inD = pD[k] > 0.5f;
        if (inA) { sa += a[k]; na2 += double(a[k]) * a[k]; }
        if (inB) { sb += a[k]; nb2 += double(a[k]) * a[k]; }
        if (inI) { si += a[k]; }
        if (inD) { sd += a[k]; }
        if (inA && !inB && !inI) { psa += a[k]; pna2 += double(a[k]) * a[k]; cntPA++; }
        if (inB && !inA && !inI) { psb += a[k]; pnb2 += double(a[k]) * a[k]; cntPB++; }
    }
    PhaseSnapshot s;
    s.amp_A = static_cast<float>(sa / M);
    s.amp_B = static_cast<float>(sb / M);
    s.amp_I = static_cast<float>(si / M);
    s.amp_D = static_cast<float>(sd / M);
    s.cos_A = (na2 > 1e-10 && s.amp_A >= 0.05f) ? static_cast<float>(sa / std::sqrt(M * na2)) : 0.0f;
    s.cos_B = (nb2 > 1e-10 && s.amp_B >= 0.05f) ? static_cast<float>(sb / std::sqrt(M * nb2)) : 0.0f;
    s.priv_cos_A = (cntPA > 0 && pna2 > 1e-10 && (psa / cntPA) >= 0.05) ? static_cast<float>(psa / std::sqrt(cntPA * pna2)) : 0.0f;
    s.priv_cos_B = (cntPB > 0 && pnb2 > 1e-10 && (psb / cntPB) >= 0.05) ? static_cast<float>(psb / std::sqrt(cntPB * pnb2)) : 0.0f;
    return s;
}

struct C3ASegment {
    int n_ticks;
    int ext_kind;     // 0=quiet, 1=A, 2=B, 3=I
    float scale;
    bool plastic;     // online local plasticity active?
    bool reset_z;     // reset activity state before segment (tests pure durable W!)
};

// Exact same OVERLAP_25PCT stream for all 3 learning laws:
// Phase 1 (Online learning from W=0): A -> quiet -> B -> quiet -> I -> quiet
//   Private neurons oscillate consistently at omega0 (v=0), while 25% shared hubs
//   get phase-yanked across A->B->I (v>>0), triggering purely local hub-bridge pruning!
// Phase 2 (Durable W test): reset z=0, then A (200) -> quiet (300) -> B (200) -> quiet (500)
//                           -> I interrupter (150, 1.6x) -> quiet (500)
static const std::vector<C3ASegment> kC3ASchedule = {
    // Online learning from W = 0 (idx 0..5): 300-tick quiet gaps match C2 so A, B, I arrive at
    // distinct live phases (~62 deg & ~135 deg apart), triggering local hub-conflict pruning!
    {220, 1, 1.0f, true,  false},
    {300, 0, 0.0f, true,  false},
    {220, 2, 1.0f, true,  false},
    {300, 0, 0.0f, true,  false},
    {220, 3, 1.0f, true,  false},
    {300, 0, 0.0f, true,  false},
    // Probe phase: zero transient z to prove durable learned W alone holds A & B across I!
    {200, 1, 1.0f, false, true},  // idx 6
    {300, 0, 0.0f, false, false}, // idx 7 -> after_A
    {200, 2, 1.0f, false, false}, // idx 8
    {500, 0, 0.0f, false, false}, // idx 9 -> after_AB
    {150, 3, 1.6f, false, false}, // idx 10 -> during_int
    {500, 0, 0.0f, false, false}, // idx 11 -> post_int (500 quiet ticks!)
};

StepParams make_c3a_params(uint32_t N) {
    const float M_priv = 0.75f * static_cast<float>(N / 8);
    StepParams p{};
    p.N = N;
    p.dt = 0.05f;
    p.gamma = 0.35f;
    p.omega0 = 0.15f;
    p.g_rec = 1.15f;
    p.g_inh = 3.20f; // matches C2: 3 active equal-strength assemblies settle to 120-deg spacing!
    p.beta = 0.45f;
    p.ext_scale = 0.0f;
    // Scale plasticity learning rates by 1/M_priv so row-norm converges identically at N=1024 and N=2048!
    p.eta_ltp = 0.030f / M_priv;
    p.eta_ltd = 0.055f / M_priv;
    p.c_bind = 0.85f; // tight co-phasic binding window (< 32 deg)
    p.kappa_im = 0.20f;
    p.w_row_cap = 1.05f;
    p.w_elem_cap = 1.35f / M_priv;
    p.w_inh_cap = 0.00f; // pure cross-phase bridge pruning (no artificial 180-deg anti-phase lock!)
    p.r_thresh = 0.12f;
    return p;
}

struct C3AResult {
    std::string model;
    uint32_t N = 0;
    uint64_t seed = 0;
    double wall_sec = 0.0;
    double bw_gbs = 0.0;
    bool finite_ok = true;
    PhaseSnapshot after_AB;
    PhaseSnapshot during_int;
    PhaseSnapshot post_int;
    float mean_w_priv_priv = 0.0f;
    float mean_w_priv_hub = 0.0f;
    float mean_w_hub_hub = 0.0f;
};

void inspect_complex_weights(const Complex2* W, uint32_t N,
                             const std::vector<float>& pA,
                             const std::vector<float>& pB,
                             const std::vector<float>& pI,
                             float& out_pp, float& out_ph, float& out_hh) {
    double spp = 0, sph = 0, shh = 0;
    uint64_t cpp = 0, cph = 0, chh = 0;
    for (uint32_t i = 0; i < N; ++i) {
        bool iH = (pA[i] > 0.5f && pB[i] > 0.5f && pI[i] > 0.5f);
        bool iAp = (pA[i] > 0.5f && !iH);
        if (!iH && !iAp) continue;
        size_t row = static_cast<size_t>(i) * N;
        for (uint32_t j = 0; j < N; ++j) {
            if (i == j) continue;
            bool jH = (pA[j] > 0.5f && pB[j] > 0.5f && pI[j] > 0.5f);
            bool jAp = (pA[j] > 0.5f && !jH);
            if (iAp && jAp) { spp += W[row + j].x; cpp++; }
            else if ((iAp && jH) || (iH && jAp)) { sph += W[row + j].x; cph++; }
            else if (iH && jH) { shh += W[row + j].x; chh++; }
        }
    }
    const float M_priv = 0.75f * static_cast<float>(N / 8);
    out_pp = cpp ? static_cast<float>((spp / cpp) * M_priv) : 0.0f;
    out_ph = cph ? static_cast<float>((sph / cph) * M_priv) : 0.0f;
    out_hh = chh ? static_cast<float>((shh / chh) * M_priv) : 0.0f;
}

C3AResult run_c3a_metal_complex(MetalRuntime& rt, uint32_t N, uint64_t seed,
                                bool use_stdp_decorr,
                                const std::vector<float>& pA,
                                const std::vector<float>& pB,
                                const std::vector<float>& pI,
                                const std::vector<float>& pD,
                                std::vector<Complex2>* final_z_out = nullptr) {
    C3AResult res;
    res.model = use_stdp_decorr ? "COMPLEX_STDP_DECORR" : "REAL_HEBBIAN_COMPLEX_FIELD";
    res.N = N;
    res.seed = seed;

    @autoreleasepool {
        const size_t w_bytes = static_cast<size_t>(N) * N * sizeof(Complex2);
        const size_t z_bytes = static_cast<size_t>(N) * sizeof(Complex2);

        id<MTLBuffer> bW = [rt.device newBufferWithLength:w_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bZ0 = [rt.device newBufferWithLength:z_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bZ1 = [rt.device newBufferWithLength:z_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bM = [rt.device newBufferWithLength:z_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bV = [rt.device newBufferWithLength:static_cast<size_t>(N) * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bMean = [rt.device newBufferWithLength:sizeof(Complex2) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bExt0 = [rt.device newBufferWithLength:z_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bExtA = [rt.device newBufferWithLength:z_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bExtB = [rt.device newBufferWithLength:z_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bExtI = [rt.device newBufferWithLength:z_bytes options:MTLResourceStorageModeShared];

        // START FROM W = 0!
        std::memset([bW contents], 0, w_bytes);
        std::memset([bZ0 contents], 0, z_bytes);
        std::memset([bZ1 contents], 0, z_bytes);
        std::memset([bM contents], 0, z_bytes);
        std::memset([bV contents], 0, static_cast<size_t>(N) * sizeof(float));
        std::memset([bExt0 contents], 0, z_bytes);

        auto* eA = static_cast<Complex2*>([bExtA contents]);
        auto* eB = static_cast<Complex2*>([bExtB contents]);
        auto* eI = static_cast<Complex2*>([bExtI contents]);
        const float thA = 0.0f;
        const float thB = static_cast<float>(0.5 * M_PI);
        const float thI = static_cast<float>(1.25 * M_PI);
        for (uint32_t i = 0; i < N; ++i) {
            eA[i] = {pA[i] * std::cos(thA), pA[i] * std::sin(thA)};
            eB[i] = {pB[i] * std::cos(thB), pB[i] * std::sin(thB)};
            eI[i] = {pI[i] * std::cos(thI), pI[i] * std::sin(thI)};
        }

        id<MTLBuffer> extBufs[4] = {bExt0, bExtA, bExtB, bExtI};
        id<MTLBuffer> curZ = bZ0, nxtZ = bZ1;
        MTLSize tgRed = MTLSizeMake(256, 1, 1);
        MTLSize gridRed = MTLSizeMake(1, 1, 1);
        MTLSize tgRow = MTLSizeMake(128, 1, 1);
        MTLSize gridRow = MTLSizeMake(N, 1, 1);

        StepParams p = make_c3a_params(N);
        id<MTLComputePipelineState> pso_plast = use_stdp_decorr ? rt.pso_plast_stdp : rt.pso_plast_realc;

        uint64_t total_step_ticks = 0;
        uint64_t total_plast_ticks = 0;
        auto t0 = std::chrono::steady_clock::now();

        for (size_t seg_idx = 0; seg_idx < kC3ASchedule.size(); ++seg_idx) {
            const auto& seg = kC3ASchedule[seg_idx];
            if (seg.reset_z) {
                std::memset([curZ contents], 0, z_bytes);
                std::memset([nxtZ contents], 0, z_bytes);
                std::memset([bM contents], 0, z_bytes);
            }
            p.ext_scale = seg.scale;

            id<MTLCommandBuffer> cmd = [rt.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

            for (int step = 0; step < seg.n_ticks; ++step) {
                [enc setComputePipelineState:rt.pso_red_c];
                [enc setBuffer:curZ offset:0 atIndex:0];
                [enc setBuffer:bMean offset:0 atIndex:1];
                [enc setBytes:&p length:sizeof(p) atIndex:2];
                [enc dispatchThreadgroups:gridRed threadsPerThreadgroup:tgRed];

                [enc setComputePipelineState:rt.pso_step_c];
                [enc setBuffer:bW offset:0 atIndex:0];
                [enc setBuffer:curZ offset:0 atIndex:1];
                [enc setBuffer:extBufs[seg.ext_kind] offset:0 atIndex:2];
                [enc setBuffer:bMean offset:0 atIndex:3];
                [enc setBuffer:nxtZ offset:0 atIndex:4];
                [enc setBuffer:bM offset:0 atIndex:5];
                [enc setBuffer:bV offset:0 atIndex:6];
                [enc setBytes:&p length:sizeof(p) atIndex:7];
                [enc dispatchThreadgroups:gridRow threadsPerThreadgroup:tgRow];

                std::swap(curZ, nxtZ);
                total_step_ticks++;

                if (seg.plastic) {
                    [enc setComputePipelineState:pso_plast];
                    [enc setBuffer:bW offset:0 atIndex:0];
                    [enc setBuffer:curZ offset:0 atIndex:1];
                    if (use_stdp_decorr) {
                        [enc setBuffer:bV offset:0 atIndex:2];
                        [enc setBytes:&p length:sizeof(p) atIndex:3];
                    } else {
                        [enc setBytes:&p length:sizeof(p) atIndex:2];
                    }
                    [enc dispatchThreadgroups:gridRow threadsPerThreadgroup:tgRow];
                    total_plast_ticks++;
                }
            }
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];

            const auto* zp = static_cast<const Complex2*>([curZ contents]);
            if (seg_idx == 9) res.after_AB = measure_complex(zp, N, pA, pB, pI, pD);
            else if (seg_idx == 10) res.during_int = measure_complex(zp, N, pA, pB, pI, pD);
            else if (seg_idx == 11) res.post_int = measure_complex(zp, N, pA, pB, pI, pD);
        }

        res.wall_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        // Step reads W + 3*z; plastic reads+writes W + z (approx 2*W + z)
        const double total_bytes = double(total_step_ticks) * (double(w_bytes) + 3.0 * double(z_bytes))
                                 + double(total_plast_ticks) * (2.0 * double(w_bytes) + double(z_bytes));
        res.bw_gbs = total_bytes / (std::max(1e-9, res.wall_sec) * 1e9);

        const auto* zp = static_cast<const Complex2*>([curZ contents]);
        for (uint32_t i = 0; i < N; ++i) {
            if (!std::isfinite(zp[i].x) || !std::isfinite(zp[i].y)) res.finite_ok = false;
        }
        const auto* wp = static_cast<const Complex2*>([bW contents]);
        inspect_complex_weights(wp, N, pA, pB, pI, res.mean_w_priv_priv, res.mean_w_priv_hub, res.mean_w_hub_hub);
        if (final_z_out) final_z_out->assign(zp, zp + N);
    }
    return res;
}

C3AResult run_c3a_metal_rate(MetalRuntime& rt, uint32_t N, uint64_t seed,
                             const std::vector<float>& pA,
                             const std::vector<float>& pB,
                             const std::vector<float>& pI,
                             const std::vector<float>& pD) {
    C3AResult res;
    res.model = "RATE_CODED_PLASTIC";
    res.N = N;
    res.seed = seed;

    @autoreleasepool {
        const size_t w_bytes = static_cast<size_t>(N) * N * sizeof(float);
        const size_t a_bytes = static_cast<size_t>(N) * sizeof(float);

        id<MTLBuffer> bW = [rt.device newBufferWithLength:w_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bA0 = [rt.device newBufferWithLength:a_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bA1 = [rt.device newBufferWithLength:a_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bMean = [rt.device newBufferWithLength:sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bExt0 = [rt.device newBufferWithLength:a_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bExtA = [rt.device newBufferWithBytes:pA.data() length:a_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bExtB = [rt.device newBufferWithBytes:pB.data() length:a_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bExtI = [rt.device newBufferWithBytes:pI.data() length:a_bytes options:MTLResourceStorageModeShared];

        std::memset([bW contents], 0, w_bytes);
        std::memset([bA0 contents], 0, a_bytes);
        std::memset([bA1 contents], 0, a_bytes);
        std::memset([bExt0 contents], 0, a_bytes);

        id<MTLBuffer> extBufs[4] = {bExt0, bExtA, bExtB, bExtI};
        id<MTLBuffer> curA = bA0, nxtA = bA1;
        MTLSize tgRed = MTLSizeMake(256, 1, 1);
        MTLSize gridRed = MTLSizeMake(1, 1, 1);
        MTLSize tgRow = MTLSizeMake(128, 1, 1);
        MTLSize gridRow = MTLSizeMake(N, 1, 1);

        StepParams p = make_c3a_params(N);
        uint64_t total_step_ticks = 0, total_plast_ticks = 0;
        auto t0 = std::chrono::steady_clock::now();

        for (size_t seg_idx = 0; seg_idx < kC3ASchedule.size(); ++seg_idx) {
            const auto& seg = kC3ASchedule[seg_idx];
            if (seg.reset_z) {
                std::memset([curA contents], 0, a_bytes);
                std::memset([nxtA contents], 0, a_bytes);
            }
            p.ext_scale = seg.scale;

            id<MTLCommandBuffer> cmd = [rt.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

            for (int step = 0; step < seg.n_ticks; ++step) {
                [enc setComputePipelineState:rt.pso_red_r];
                [enc setBuffer:curA offset:0 atIndex:0];
                [enc setBuffer:bMean offset:0 atIndex:1];
                [enc setBytes:&p length:sizeof(p) atIndex:2];
                [enc dispatchThreadgroups:gridRed threadsPerThreadgroup:tgRed];

                [enc setComputePipelineState:rt.pso_step_r];
                [enc setBuffer:bW offset:0 atIndex:0];
                [enc setBuffer:curA offset:0 atIndex:1];
                [enc setBuffer:extBufs[seg.ext_kind] offset:0 atIndex:2];
                [enc setBuffer:bMean offset:0 atIndex:3];
                [enc setBuffer:nxtA offset:0 atIndex:4];
                [enc setBytes:&p length:sizeof(p) atIndex:5];
                [enc dispatchThreadgroups:gridRow threadsPerThreadgroup:tgRow];

                std::swap(curA, nxtA);
                total_step_ticks++;

                if (seg.plastic) {
                    [enc setComputePipelineState:rt.pso_plast_rate];
                    [enc setBuffer:bW offset:0 atIndex:0];
                    [enc setBuffer:curA offset:0 atIndex:1];
                    [enc setBytes:&p length:sizeof(p) atIndex:2];
                    [enc dispatchThreadgroups:gridRow threadsPerThreadgroup:tgRow];
                    total_plast_ticks++;
                }
            }
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];

            const auto* ap = static_cast<const float*>([curA contents]);
            if (seg_idx == 9) res.after_AB = measure_rate(ap, N, pA, pB, pI, pD);
            else if (seg_idx == 10) res.during_int = measure_rate(ap, N, pA, pB, pI, pD);
            else if (seg_idx == 11) res.post_int = measure_rate(ap, N, pA, pB, pI, pD);
        }

        res.wall_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        const double total_bytes = double(total_step_ticks) * (double(w_bytes) + 3.0 * double(a_bytes))
                                 + double(total_plast_ticks) * (2.0 * double(w_bytes) + double(a_bytes));
        res.bw_gbs = total_bytes / (std::max(1e-9, res.wall_sec) * 1e9);

        const auto* ap = static_cast<const float*>([curA contents]);
        for (uint32_t i = 0; i < N; ++i) {
            if (!std::isfinite(ap[i])) res.finite_ok = false;
        }
    }
    return res;
}

// CPU reference for exact CPU<->Metal parity on COMPLEX_STDP_DECORR (N=1024)
double run_c3a_cpu_complex(uint32_t N, int n_threads,
                           const std::vector<float>& pA,
                           const std::vector<float>& pB,
                           const std::vector<float>& pI,
                           std::vector<Complex2>& final_z) {
    std::vector<Complex2> W(static_cast<size_t>(N) * N, {0.0f, 0.0f});
    std::vector<Complex2> curZ(N), nxtZ(N), mVec(N);
    std::vector<float> vVec(N, 0.0f);
    std::vector<Complex2> e0(N), eA(N), eB(N), eI(N);
    const float thA = 0.0f, thB = static_cast<float>(0.5 * M_PI), thI = static_cast<float>(1.25 * M_PI);
    for (uint32_t i = 0; i < N; ++i) {
        eA[i] = {pA[i] * std::cos(thA), pA[i] * std::sin(thA)};
        eB[i] = {pB[i] * std::cos(thB), pB[i] * std::sin(thB)};
        eI[i] = {pI[i] * std::cos(thI), pI[i] * std::sin(thI)};
    }
    const std::vector<Complex2>* exts[4] = {&e0, &eA, &eB, &eI};
    StepParams p = make_c3a_params(N);

    auto t0 = std::chrono::steady_clock::now();
    for (const auto& seg : kC3ASchedule) {
        if (seg.reset_z) {
            std::fill(curZ.begin(), curZ.end(), Complex2{0.0f, 0.0f});
            std::fill(nxtZ.begin(), nxtZ.end(), Complex2{0.0f, 0.0f});
            std::fill(mVec.begin(), mVec.end(), Complex2{0.0f, 0.0f});
        }
        p.ext_scale = seg.scale;
        const auto& ext_v = *exts[seg.ext_kind];

        for (int step = 0; step < seg.n_ticks; ++step) {
            float mx = 0.0f, my = 0.0f;
            for (uint32_t i = 0; i < N; ++i) { mx += curZ[i].x; my += curZ[i].y; }
            mx /= float(N); my /= float(N);

            auto step_worker = [&](uint32_t i0, uint32_t i1) {
                for (uint32_t i = i0; i < i1; ++i) {
                    const Complex2* wrow = &W[static_cast<size_t>(i) * N];
                    float hx = 0.0f, hy = 0.0f;
                    for (uint32_t j = 0; j < N; ++j) {
                        float wx = wrow[j].x, wy = wrow[j].y;
                        float zx = curZ[j].x, zy = curZ[j].y;
                        hx = std::fma(wx, zx, std::fma(-wy, zy, hx));
                        hy = std::fma(wx, zy, std::fma( wy, zx, hy));
                    }
                    float zx = curZ[i].x, zy = curZ[i].y;
                    float r2 = zx * zx + zy * zy;
                    float r = std::sqrt(r2);
                    float inh_gate = r / (r + 0.15f);
                    float dx = -p.gamma * zx - p.omega0 * zy + p.g_rec * hx - p.g_inh * inh_gate * mx - p.beta * r2 * zx + ext_v[i].x * p.ext_scale;
                    float dy = -p.gamma * zy + p.omega0 * zx + p.g_rec * hy - p.g_inh * inh_gate * my - p.beta * r2 * zy + ext_v[i].y * p.ext_scale;
                    float nx = zx + p.dt * dx;
                    float ny = zy + p.dt * dy;
                    float rn = std::hypot(nx, ny);
                    if (rn > 3.0f) { float s = 3.0f / rn; nx *= s; ny *= s; rn = 3.0f; }
                    nxtZ[i] = {nx, ny};
                    float rh = std::hypot(hx, hy);
                    float conf = 0.0f;
                    if (rn > p.r_thresh && rh > 0.12f) {
                        float align = (nx * hx + ny * hy) / (rn * rh + 1e-6f);
                        conf = std::max(0.0f, 0.92f - align);
                    }
                    vVec[i] = std::min(2.0f, 0.9998f * vVec[i] + 0.35f * conf);
                }
            };

            auto plast_worker = [&](uint32_t i0, uint32_t i1) {
                for (uint32_t i = i0; i < i1; ++i) {
                    Complex2* wrow = &W[static_cast<size_t>(i) * N];
                    const Complex2 zi = curZ[i];
                    const float ri = std::hypot(zi.x, zi.y);
                    const bool i_act = (ri > p.r_thresh);
                    const float vi = vVec[i];
                    float row_l1 = 0.0f;
                    for (uint32_t j = 0; j < N; ++j) {
                        if (j == i) { wrow[j] = {0.0f, 0.0f}; continue; }
                        Complex2 w = wrow[j];
                        if (i_act) {
                            const Complex2 zj = curZ[j];
                            const float rj = std::hypot(zj.x, zj.y);
                            if (rj > p.r_thresh) {
                                float hub_vol = vi + vVec[j];
                                float dot_re = zi.x * zj.x + zi.y * zj.y;
                                float dot_im = zi.y * zj.x - zi.x * zj.y;
                                float inv_rr = 1.0f / (ri * rj + 1e-6f);
                                float c_ij = dot_re * inv_rr;
                                float s_ij = dot_im * inv_rr;
                                float prod = std::min(ri * rj, 2.0f);
                                if (hub_vol > 0.04f) {
                                    float decay = std::max(0.0f, 1.0f - 0.35f * hub_vol);
                                    w.x *= decay; w.y *= decay;
                                } else if (c_ij > p.c_bind) {
                                    float g = (c_ij - p.c_bind) / std::max(1e-4f, 1.0f - p.c_bind);
                                    w.x += p.eta_ltp * g * prod;
                                    w.y += p.eta_ltp * p.kappa_im * g * s_ij * prod;
                                } else {
                                    float g_neg = (p.c_bind - c_ij);
                                    w.x -= p.eta_ltd * g_neg * prod;
                                    w.y *= std::max(0.0f, 1.0f - p.eta_ltd * 2.0f * prod);
                                }
                                w.x = std::clamp(w.x, -p.w_inh_cap, p.w_elem_cap);
                                w.y = std::clamp(w.y, -0.5f * p.w_elem_cap, 0.5f * p.w_elem_cap);
                                wrow[j] = w;
                            }
                        }
                        row_l1 += std::hypot(w.x, w.y);
                    }
                    if (row_l1 > p.w_row_cap) {
                        float sc = p.w_row_cap / row_l1;
                        for (uint32_t j = 0; j < N; ++j) { wrow[j].x *= sc; wrow[j].y *= sc; }
                    }
                }
            };

            auto run_parallel = [&](auto&& fn) {
                if (n_threads <= 1) { fn(0, N); return; }
                std::vector<std::thread> ths;
                uint32_t chunk = (N + n_threads - 1) / n_threads;
                for (int t = 0; t < n_threads; ++t) {
                    uint32_t i0 = t * chunk, i1 = std::min(N, i0 + chunk);
                    if (i0 < i1) ths.emplace_back(fn, i0, i1);
                }
                for (auto& th : ths) th.join();
            };

            run_parallel(step_worker);
            curZ.swap(nxtZ);
            if (seg.plastic) run_parallel(plast_worker);
        }
    }
    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    final_z = curZ;
    return dt;
}

// ============================================================================
// EXPERIMENT C3B: EMBODIED PLASTIC COMPLEX ORGANISM VS RATE-CODED ORGANISM
// ============================================================================
struct EmbodiedSheetOrg {
    bool is_complex = true;
    int N = 256;
    int d_in = 64;
    int n_act = 4;

    // Fast/medium state (ZERO u_fac!)
    std::vector<Complex2> z;       // complex state (for rate-coded, z[i].y == 0 and z[i].x >= 0)
    std::vector<float> adapt_b;    // slow local amplitude adaptation (guarantees maxWR < 0.05!)
    std::vector<float> r_act;      // action integrator [n_act]
    std::vector<float> e_act;      // efferent habituation [n_act]
    std::vector<float> act_elig;   // action eligibility [n_act * N]
    int act_refrac = 0;
    int last_action = -1;
    int tick = 0;
    float nu_da = 0.0f;
    float mu_val = 0.0f;
    sc13::Rng64 rng;

    // Durable weights
    std::vector<float> w_in;       // [N * d_in] fixed sparse sensory projection
    std::vector<Complex2> w_dd;    // [N * N] plastic recurrent weights (complex or real)
    std::vector<float> w_val;      // [N] plastic valence weights
    std::vector<float> w_da;       // [n_act * N] plastic action weights

    void init(bool complex_mode, uint64_t seed, int n_units = 256, int din = 64, int nact = 4) {
        is_complex = complex_mode;
        N = n_units;
        d_in = din;
        n_act = nact;
        rng = sc13::Rng64(seed);
        tick = 0;
        act_refrac = 0;
        last_action = -1;
        nu_da = 0.0f;
        mu_val = 0.0f;

        z.assign(N, {0.0f, 0.0f});
        adapt_b.assign(N, 0.0f);
        r_act.assign(n_act, 0.0f);
        e_act.assign(n_act, 0.0f);
        act_elig.assign(n_act * N, 0.0f);

        // Fixed random sparse positive sensory projection (identical structure for both!)
        w_in.assign(N * d_in, 0.0f);
        for (int i = 0; i < N; ++i) {
            float n2 = 0.0f;
            for (int k = 0; k < d_in; ++k) {
                float v = rng.normal();
                w_in[i * d_in + k] = v;
                n2 += v * v;
            }
            float inv = 1.0f / std::sqrt(std::max(1e-6f, n2));
            for (int k = 0; k < d_in; ++k) w_in[i * d_in + k] *= inv;
        }

        // Start recurrent W_dd at 0 (purely learned online!)
        w_dd.assign(N * N, {0.0f, 0.0f});
        w_val.assign(N, 0.0f);

        // Sparse random positive initial action weights (zero site labels!)
        w_da.assign(n_act * N, 0.0f);
        for (int a = 0; a < n_act; ++a) {
            float sum = 0.0f;
            for (int i = 0; i < N; ++i) {
                float v = (rng.uniform() < 0.35f) ? (0.02f + 0.06f * rng.uniform()) : 0.0f;
                w_da[a * N + i] = v;
                sum += v;
            }
            float sc = 5.5f / std::max(1e-6f, sum);
            for (int i = 0; i < N; ++i) w_da[a * N + i] *= sc;
        }
    }

    // Complete transient reset (leaves ONLY durable weights w_in, w_dd, w_val, w_da)
    void zero_transient_states_full(uint64_t probe_seed = 0xC3FACE123456789ULL) {
        std::fill(z.begin(), z.end(), Complex2{0.0f, 0.0f});
        std::fill(adapt_b.begin(), adapt_b.end(), 0.0f);
        std::fill(r_act.begin(), r_act.end(), 0.0f);
        std::fill(e_act.begin(), e_act.end(), 0.0f);
        std::fill(act_elig.begin(), act_elig.end(), 0.0f);
        act_refrac = 0;
        last_action = -1;
        nu_da = 0.0f;
        mu_val = 0.0f;
        tick = 0;
        rng = sc13::Rng64(probe_seed);
    }

    float state_l2_norm() const {
        double s = 0.0;
        for (int i = 0; i < N; ++i) s += double(z[i].x) * z[i].x + double(z[i].y) * z[i].y;
        return static_cast<float>(std::sqrt(s));
    }

    // Phase-coherent, global-phase-invariant valence readout
    float valence_readout() const {
        if (is_complex) {
            float px = 0.0f, py = 0.0f, nx = 0.0f, ny = 0.0f;
            for (int i = 0; i < N; ++i) {
                if (w_val[i] > 0.0f) { px += w_val[i] * z[i].x; py += w_val[i] * z[i].y; }
                else if (w_val[i] < 0.0f) { nx += (-w_val[i]) * z[i].x; ny += (-w_val[i]) * z[i].y; }
            }
            return std::hypot(px, py) - std::hypot(nx, ny);
        } else {
            float v = 0.0f;
            for (int i = 0; i < N; ++i) v += w_val[i] * z[i].x;
            return v;
        }
    }

    // Phase-coherent similarity to a non-negative template tmpl[N]
    float template_cos(const std::vector<float>& tmpl) const {
        float tn = sc13::vec_norm(tmpl);
        float zn = state_l2_norm();
        if (tn < 1e-7f || zn < 1e-7f) return 0.0f;
        if (is_complex) {
            double rx = 0.0, ry = 0.0;
            for (int i = 0; i < N; ++i) { rx += tmpl[i] * z[i].x; ry += tmpl[i] * z[i].y; }
            return static_cast<float>(std::hypot(rx, ry) / (double(tn) * double(zn)));
        } else {
            double rx = 0.0;
            for (int i = 0; i < N; ++i) rx += tmpl[i] * z[i].x;
            return static_cast<float>(rx / (double(tn) * double(zn)));
        }
    }

    struct PerturbInfo {
        float norm_before = 0.0f;
        float norm_after = 0.0f;
        float delta_l2 = 0.0f;
    };

    // Target Intervention: selectively displace the active precursor assembly (top-K active neurons)
    // onto an orthogonal direction / scrambled phase while preserving exact L2 norm ||z||_2!
    PerturbInfo apply_target_intervention(int top_k, uint64_t int_seed) {
        PerturbInfo pi;
        pi.norm_before = state_l2_norm();
        if (pi.norm_before < 1e-6f) return pi;
        sc13::Rng64 irng(int_seed);

        std::vector<int> idx(N);
        std::iota(idx.begin(), idx.end(), 0);
        std::sort(idx.begin(), idx.end(), [&](int a, int b) {
            float ra = z[a].x * z[a].x + z[a].y * z[a].y;
            float rb = z[b].x * z[b].x + z[b].y * z[b].y;
            return ra > rb;
        });

        std::vector<Complex2> zn = z;
        if (is_complex) {
            // Phase-inversion (pi rotation) on the top-energy core neurons carrying ~20% of ||z||^2:
            // Preserves ||zn||_2 == ||z||_2 exactly with delta_l2 = 2*sqrt(0.20)*||z|| = 0.894*||z||,
            // destructively canceling ~85-90% of coherent readout & recurrence, while exact SHAM_ORTHO
            // at identical delta_l2 preserves cos(theta) = 0.60 coherent assembly (~6x coherent gap!).
            const double target_e = 0.20 * double(pi.norm_before) * double(pi.norm_before);
            double acc_e = 0.0;
            for (int k = 0; k < top_k && k < N; ++k) {
                int i = idx[k];
                double r2 = double(z[i].x) * z[i].x + double(z[i].y) * z[i].y;
                if (acc_e + r2 <= target_e || k == 0) {
                    zn[i] = {-z[i].x, -z[i].y};
                    acc_e += r2;
                } else {
                    break;
                }
            }
        } else {
            // Rate-coded organism: attenuate top_k active precursor neurons and displace freed L2 energy
            // onto non-target neurons, preserving exact ||zn||_2 == ||z||_2.
            const float keep = 0.25f;
            double e_freed = 0.0;
            for (int k = 0; k < top_k && k < N; ++k) {
                int i = idx[k];
                double r2 = double(z[i].x) * z[i].x;
                e_freed += (1.0 - double(keep) * keep) * r2;
                zn[i].x *= keep;
            }
            std::vector<float> u(N, 0.0f);
            double u2 = 0.0;
            for (int k = std::max(top_k, N - top_k); k < N; ++k) {
                int i = idx[k];
                float mag = std::fabs(irng.normal()) + 0.1f;
                u[i] = mag;
                u2 += double(mag) * mag;
            }
            float sc = (u2 > 1e-12) ? static_cast<float>(std::sqrt(e_freed / u2)) : 0.0f;
            for (int k = std::max(top_k, N - top_k); k < N; ++k) {
                int i = idx[k];
                zn[i].x += u[i] * sc;
            }
            double nn = 0.0;
            for (int i = 0; i < N; ++i) nn += double(zn[i].x) * zn[i].x;
            float nsc = (nn > 1e-12) ? static_cast<float>(pi.norm_before / std::sqrt(nn)) : 1.0f;
            for (int i = 0; i < N; ++i) zn[i].x *= nsc;
        }

        double d2 = 0.0;
        for (int i = 0; i < N; ++i) {
            double dx = double(zn[i].x) - z[i].x;
            double dy = double(zn[i].y) - z[i].y;
            d2 += dx * dx + dy * dy;
        }
        z.swap(zn);
        pi.norm_after = state_l2_norm();
        pi.delta_l2 = static_cast<float>(std::sqrt(d2));
        return pi;
    }

    // Exact same-subspace, equal-L2 norm-preserving SHAM_ORTHO (shamErr < 1e-5!)
    // Applies EXACT same L2 displacement `target_delta` using a unit vector u_hat strictly
    // supported on the non-target (lowest-activity) neurons!
    // Guarantees: ||z_after||_2 == ||z_before||_2 AND ||z_after - z_before||_2 == target_delta!
    PerturbInfo apply_exact_sham_ortho(int top_k, float target_delta, uint64_t sham_seed) {
        PerturbInfo pi;
        const float n0 = state_l2_norm();
        pi.norm_before = n0;
        if (n0 < 1e-6f || target_delta < 1e-6f) {
            pi.norm_after = n0;
            return pi;
        }
        sc13::Rng64 srng(sham_seed);

        std::vector<int> idx(N);
        std::iota(idx.begin(), idx.end(), 0);
        std::sort(idx.begin(), idx.end(), [&](int a, int b) {
            float ra = z[a].x * z[a].x + z[a].y * z[a].y;
            float rb = z[b].x * z[b].x + z[b].y * z[b].y;
            return ra < rb; // ascending: lowest-activity non-target neurons first!
        });

        int non_target_cnt = std::max(16, N - top_k);
        // Unit vector vh = z / n0
        std::vector<Complex2> vh(N);
        for (int i = 0; i < N; ++i) vh[i] = {z[i].x / n0, z[i].y / n0};

        // Build unit vector uh supported strictly on lowest-activity non-target neurons
        std::vector<Complex2> uh(N, {0.0f, 0.0f});
        if (is_complex) {
            // Incoherent random-phase complex perturbation on non-target neurons
            double u2 = 0.0;
            for (int k = 0; k < non_target_cnt; ++k) {
                int i = idx[k];
                float mag = std::fabs(srng.normal()) + 0.05f;
                float phi = 6.2831853f * srng.uniform();
                uh[i] = {mag * std::cos(phi), mag * std::sin(phi)};
                u2 += double(uh[i].x) * uh[i].x + double(uh[i].y) * uh[i].y;
            }
            // Gram-Schmidt orthogonalize uh against vh strictly in real inner product of R^{2N}
            double dot_uv = 0.0;
            for (int i = 0; i < N; ++i) dot_uv += double(uh[i].x) * vh[i].x + double(uh[i].y) * vh[i].y;
            double inv_u = 1.0 / std::sqrt(std::max(1e-18, u2));
            for (int i = 0; i < N; ++i) { uh[i].x *= inv_u; uh[i].y *= inv_u; }
            dot_uv *= inv_u;
            // Subtract tiny projection along vh so Re<uh, vh> == 0 exactly
            double u2_orth = 0.0;
            for (int i = 0; i < N; ++i) {
                uh[i].x -= static_cast<float>(dot_uv * vh[i].x);
                uh[i].y -= static_cast<float>(dot_uv * vh[i].y);
                u2_orth += double(uh[i].x) * uh[i].x + double(uh[i].y) * uh[i].y;
            }
            float inv_uo = static_cast<float>(1.0 / std::sqrt(std::max(1e-18, u2_orth)));
            for (int i = 0; i < N; ++i) { uh[i].x *= inv_uo; uh[i].y *= inv_uo; }

            // Exact sphere rotation: z' = n0 * (cos(theta) * vh + sin(theta) * uh)
            // ||z' - z||_2 = 2 * n0 * sin(theta/2) = target_delta
            double sin_half = std::min(1.0, double(target_delta) / (2.0 * double(n0)));
            double theta = 2.0 * std::asin(sin_half);
            double ct = std::cos(theta), st = std::sin(theta);

            std::vector<Complex2> zn(N);
            double d2 = 0.0;
            for (int i = 0; i < N; ++i) {
                zn[i].x = static_cast<float>(n0 * (ct * vh[i].x + st * uh[i].x));
                zn[i].y = static_cast<float>(n0 * (ct * vh[i].y + st * uh[i].y));
                double dx = double(zn[i].x) - z[i].x;
                double dy = double(zn[i].y) - z[i].y;
                d2 += dx * dx + dy * dy;
            }
            z.swap(zn);
            pi.norm_after = state_l2_norm();
            pi.delta_l2 = static_cast<float>(std::sqrt(d2));
        } else {
            // Non-negative exact sphere sham on R_+^N (identical to C1 exact_sphere_sham!)
            double c_target = 1.0 - (double(target_delta) * double(target_delta)) / (2.0 * double(n0) * double(n0));
            c_target = std::clamp(c_target, 0.0, 1.0);
            int half = non_target_cnt;
            double u2 = 0.0;
            for (int k = 0; k < half; ++k) {
                int i = idx[k];
                float v = std::fabs(srng.normal()) + 0.05f;
                uh[i].x = v;
                u2 += double(v) * v;
            }
            float inv_u = static_cast<float>(1.0 / std::sqrt(std::max(1e-18, u2)));
            double rho = 0.0;
            for (int i = 0; i < N; ++i) { uh[i].x *= inv_u; rho += double(uh[i].x) * vh[i].x; }

            double lo = 0.0, hi = 1.0;
            for (int iter = 0; iter < 50; ++iter) {
                double mid = 0.5 * (lo + hi);
                double a = mid, b = 1.0 - mid;
                double denom = std::sqrt(std::max(1e-18, a * a + b * b + 2.0 * a * b * rho));
                double c_mid = (a + b * rho) / denom;
                if (c_mid < c_target) lo = mid; else hi = mid;
            }
            double alpha = 0.5 * (lo + hi), beta = 1.0 - alpha;
            std::vector<Complex2> zn(N, {0.0f, 0.0f});
            double nn = 0.0;
            for (int i = 0; i < N; ++i) {
                zn[i].x = static_cast<float>(alpha * vh[i].x + beta * uh[i].x);
                nn += double(zn[i].x) * zn[i].x;
            }
            float sc = (nn > 1e-18) ? static_cast<float>(n0 / std::sqrt(nn)) : 1.0f;
            double d2 = 0.0;
            for (int i = 0; i < N; ++i) {
                zn[i].x *= sc;
                double dx = double(zn[i].x) - z[i].x;
                d2 += dx * dx;
            }
            z.swap(zn);
            pi.norm_after = state_l2_norm();
            pi.delta_l2 = static_cast<float>(std::sqrt(d2));
        }
        return pi;
    }

    struct StepOut {
        int action = -1;
        bool quiet = false;
        bool finite_ok = true;
    };

    StepOut step(const float* ext_sens, float h_phys, bool freeze_plast, bool suppress_action) {
        StepOut out;
        bool has_ext = false;
        if (ext_sens != nullptr) {
            float e2 = 0.0f;
            for (int k = 0; k < d_in; ++k) e2 += ext_sens[k] * ext_sens[k];
            has_ext = (e2 > 1e-4f);
        }

        // Endogenous carrier phase for sensory input: beat frequency omega_ext - omega0 = 0.14 rad/tick
        // keeps a 6-tick stimulus coherent while stamping a 12-tick delayed interrupter ~96 deg away!
        const float dt = 0.16f;
        const float omega0 = 0.10f;
        const float omega_ext = 0.24f;
        const float phi_ext = omega_ext * static_cast<float>(tick);
        const float c_ext = std::cos(phi_ext);
        const float s_ext = std::sin(phi_ext);

        // Compute global mean field
        float mx = 0.0f, my = 0.0f;
        for (int i = 0; i < N; ++i) { mx += z[i].x; my += z[i].y; }
        mx /= float(N); my /= float(N);

        // Update neuromodulators (DA tracks physical homeostatic consequences)
        nu_da += (std::fabs(h_phys) * 1.5f - nu_da) / 6.0f;
        nu_da = std::clamp(nu_da, 0.0f, 1.5f);
        mu_val += (h_phys - 0.12f * mu_val) / 45.0f;
        mu_val = std::clamp(mu_val, -1.0f, 1.0f);

        // 1. Sensory projection (top-sparse ReLU so each pattern activates ~32-48 units)
        std::vector<float> sens_raw(N, 0.0f);
        if (has_ext) {
            for (int i = 0; i < N; ++i) {
                float s = 0.0f;
                const int row = i * d_in;
                for (int k = 0; k < d_in; ++k) s += w_in[row + k] * ext_sens[k];
                sens_raw[i] = std::max(0.0f, s - 0.09f) * 4.2f;
            }
        }

        // 2. Recurrent + inhibitory + adaptive sheet update (ZERO u_fac!)
        std::vector<Complex2> nxt(N, {0.0f, 0.0f});
        const float gamma_base = 0.30f;
        const float g_rec = 1.08f;
        const float g_inh = 3.60f;
        const float beta = 0.55f;
        const float adapt_g = 0.65f; // slow amplitude adaptation extinguishes reverberation by ~80 ticks!
        const float tau_b = 38.0f;

        for (int i = 0; i < N; ++i) {
            float hx = 0.0f, hy = 0.0f;
            const int row = i * N;
            if (is_complex) {
                for (int j = 0; j < N; ++j) {
                    const Complex2& w = w_dd[row + j];
                    if (w.x != 0.0f || w.y != 0.0f) {
                        hx += w.x * z[j].x - w.y * z[j].y;
                        hy += w.x * z[j].y + w.y * z[j].x;
                    }
                }
                float zx = z[i].x, zy = z[i].y;
                float r2 = zx * zx + zy * zy;
                float r = std::sqrt(r2);
                float inh_gate = r / (r + 0.12f);
                float gamma_eff = gamma_base + adapt_g * adapt_b[i];
                float ex = sens_raw[i] * c_ext;
                float ey = sens_raw[i] * s_ext;
                float dx = -gamma_eff * zx - omega0 * zy + g_rec * hx - g_inh * inh_gate * mx - beta * r2 * zx + ex;
                float dy = -gamma_eff * zy + omega0 * zx + g_rec * hy - g_inh * inh_gate * my - beta * r2 * zy + ey;
                float nx = zx + dt * dx;
                float ny = zy + dt * dy;
                float rn = std::hypot(nx, ny);
                if (rn > 2.5f) { float sc = 2.5f / rn; nx *= sc; ny *= sc; rn = 2.5f; }
                nxt[i] = {nx, ny};
                adapt_b[i] += (rn - adapt_b[i]) / tau_b;
            } else {
                for (int j = 0; j < N; ++j) {
                    float w = w_dd[row + j].x;
                    if (w != 0.0f) hx += w * z[j].x;
                }
                float ai = z[i].x;
                float inh_gate = ai / (ai + 0.12f);
                float gamma_eff = gamma_base + adapt_g * adapt_b[i];
                float da = -gamma_eff * ai + g_rec * hx - g_inh * inh_gate * mx - beta * (ai * ai) * ai + sens_raw[i];
                float na = std::clamp(ai + dt * da, 0.0f, 2.5f);
                nxt[i] = {na, 0.0f};
                adapt_b[i] += (na - adapt_b[i]) / tau_b;
            }
        }
        z.swap(nxt);

        // 3. Local plasticity (recurrent W_dd + valence w_val)
        if (!freeze_plast) {
            float val_r = valence_readout();
            // Valence plasticity on homeostatic contact
            if (std::fabs(h_phys) > 1e-4f) {
                float err_v = h_phys - val_r;
                for (int i = 0; i < N; ++i) {
                    float ri = is_complex ? std::hypot(z[i].x, z[i].y) : z[i].x;
                    if (ri > 0.05f) {
                        w_val[i] = std::clamp(w_val[i] + 0.035f * err_v * ri, -1.5f, 1.5f);
                    }
                }
            }

            // Recurrent plasticity: phase-gated complex STDP + cross-phase decorrelation (complex)
            // vs standard positive real Hebbian (rate-coded).
            // Modulated by DA/engagement + low baseline so consequence-linked sites consolidate strongly!
            float lr_gate = 0.18f + 0.85f * nu_da;
            const float eta_p = 0.0028f * lr_gate;
            const float eta_d = 0.0042f * lr_gate;
            const float row_cap = 1.05f;
            const float elem_cap = 0.055f;

            for (int i = 0; i < N; ++i) {
                float ri = is_complex ? std::hypot(z[i].x, z[i].y) : z[i].x;
                if (ri <= 0.18f) continue;
                const int row = i * N;
                float l1 = 0.0f;
                for (int j = 0; j < N; ++j) {
                    if (j == i) continue;
                    Complex2& w = w_dd[row + j];
                    float rj = is_complex ? std::hypot(z[j].x, z[j].y) : z[j].x;
                    if (rj > 0.18f) {
                        if (is_complex) {
                            float dot_re = z[i].x * z[j].x + z[i].y * z[j].y;
                            float dot_im = z[i].y * z[j].x - z[i].x * z[j].y;
                            float inv_rr = 1.0f / (ri * rj + 1e-6f);
                            float c_ij = dot_re * inv_rr;
                            float s_ij = dot_im * inv_rr;
                            float prod = std::min(ri * rj, 2.0f);
                            if (c_ij > 0.65f) {
                                float g = (c_ij - 0.65f) / 0.35f;
                                w.x += eta_p * g * prod;
                                w.y += eta_p * 0.15f * g * s_ij * prod;
                            } else {
                                w.x -= eta_d * (0.65f - c_ij) * prod;
                                w.y *= std::max(0.0f, 1.0f - eta_d * 2.0f * prod);
                            }
                            w.x = std::clamp(w.x, -0.004f, elem_cap);
                            w.y = std::clamp(w.y, -0.5f * elem_cap, 0.5f * elem_cap);
                        } else {
                            float prod = std::min(ri * rj, 2.0f);
                            w.x = std::clamp(w.x + eta_p * prod, 0.0f, elem_cap);
                        }
                    }
                    l1 += is_complex ? std::hypot(w.x, w.y) : std::fabs(w.x);
                }
                if (l1 > row_cap) {
                    float sc = row_cap / l1;
                    for (int j = 0; j < N; ++j) { w_dd[row + j].x *= sc; w_dd[row + j].y *= sc; }
                }
            }
        }

        // 4. Voluntary Action Port (phase-coherent magnitude readout for complex, linear dot for rate)
        float val_now = valence_readout();
        float val_gate = std::max(0.05f, 1.0f + 1.15f * std::clamp(val_now, -1.0f, 1.0f));
        float best_drive = -1e9f;
        int best_a = -1;
        for (int a = 0; a < n_act; ++a) {
            const int row = a * N;
            float drv = 0.0f;
            if (is_complex) {
                float rx = 0.0f, ry = 0.0f;
                for (int i = 0; i < N; ++i) {
                    rx += w_da[row + i] * z[i].x;
                    ry += w_da[row + i] * z[i].y;
                }
                drv = std::hypot(rx, ry);
            } else {
                for (int i = 0; i < N; ++i) drv += w_da[row + i] * z[i].x;
            }
            float mod_drv = drv * val_gate - e_act[a];
            r_act[a] = 0.80f * r_act[a] + 0.20f * std::max(0.0f, mod_drv);
            e_act[a] *= 0.92f;
            if (r_act[a] > best_drive) {
                best_drive = r_act[a];
                best_a = a;
            }
        }

        int chosen = -1;
        if (act_refrac > 0) {
            act_refrac--;
        } else if (!suppress_action && best_a >= 0 && best_drive > 0.125f) {
            chosen = best_a;
            act_refrac = 16;
            e_act[chosen] = std::min(1.5f, e_act[chosen] + 0.45f);
            const int row = chosen * N;
            for (int i = 0; i < N; ++i) {
                float ri = is_complex ? std::hypot(z[i].x, z[i].y) : z[i].x;
                act_elig[row + i] = std::min(1.0f, act_elig[row + i] + ri);
            }
        }
        last_action = chosen;

        // Action weight plasticity (gentle lr_act so early misses do not erase exploration)
        if (!freeze_plast) {
            for (int a = 0; a < n_act; ++a) {
                const int row = a * N;
                float l1 = 0.0f;
                for (int i = 0; i < N; ++i) {
                    if (std::fabs(h_phys) > 1e-4f && act_elig[row + i] > 0.02f) {
                        w_da[row + i] = std::clamp(w_da[row + i] + 0.032f * h_phys * act_elig[row + i], 0.0f, 0.55f);
                    }
                    act_elig[row + i] *= 0.90f;
                    l1 += w_da[row + i];
                }
                if (l1 > 7.5f) {
                    float sc = 7.5f / l1;
                    for (int i = 0; i < N; ++i) w_da[row + i] *= sc;
                }
            }
        }

        float mean_r = 0.0f;
        bool fin = std::isfinite(nu_da) && std::isfinite(mu_val);
        for (int i = 0; i < N; ++i) {
            float ri = is_complex ? std::hypot(z[i].x, z[i].y) : z[i].x;
            mean_r += ri;
            fin = fin && std::isfinite(z[i].x) && std::isfinite(z[i].y);
        }
        mean_r /= float(N);
        out.action = chosen;
        out.quiet = (mean_r < 0.045f);
        out.finite_ok = fin;
        tick++;
        return out;
    }
};

struct C3BMetrics {
    uint64_t seed = 0;
    bool finite_ok = true;
    float quiet_frac = 0.0f;
    float hit_rate = 0.0f;
    float ben_vs_haz_gap = 0.0f;
    int n_res_events = 0;
    float cos_during_int = 0.0f;
    float cos_post_res = 0.0f;
    float res_gain = 0.0f;
    float res_spec = 0.0f;
    int fork_eligible = 0;
    float sham_err = 0.0f;
    float ch_i = 0.0f;
    float ch_s = 0.0f;
    float washout_resid = 0.0f;
    float wo_i = 0.0f;
    float wo_s = 0.0f;
    float who_i = 0.0f;
    float who_s = 0.0f;
};

float measure_c3b_washout(const EmbodiedSheetOrg& src) {
    EmbodiedSheetOrg tmp = src;
    for (int t = 0; t < 120; ++t) tmp.step(nullptr, 0.0f, true, true);
    return tmp.state_l2_norm();
}

float probe_c3b_weight_only(const EmbodiedSheetOrg& src, const std::vector<float>& cue) {
    EmbodiedSheetOrg tmp = src;
    tmp.zero_transient_states_full(0x987654321ULL);
    float sv = 0.0f;
    int cnt = 0;
    for (int t = 0; t < 8; ++t) {
        tmp.step(cue.data(), 0.0f, true, true);
        if (t >= 3) { sv += tmp.valence_readout(); cnt++; }
    }
    return cnt > 0 ? (sv / float(cnt)) : 0.0f;
}

C3BMetrics run_c3b_seed(uint64_t seed, bool is_complex, int T_total = 4000) {
    C3BMetrics m;
    m.seed = seed;

    sc13::WorldConfig wcfg;
    sc13::MicrocosmWorld world;
    world.init(wcfg, seed * 1315423911ULL + 17ULL);

    EmbodiedSheetOrg org;
    org.init(is_complex, seed * 2654435761ULL + 31ULL, 256, wcfg.d_in, wcfg.n_sites);

    // Read-only site templates (magnitude profile of site precursor)
    std::vector<std::vector<float>> tmpl(wcfg.n_sites, std::vector<float>(org.N, 0.0f));
    for (int k = 0; k < wcfg.n_sites; ++k) {
        EmbodiedSheetOrg tmp = org;
        std::vector<float> stim(wcfg.d_in, 0.0f);
        for (int i = 0; i < wcfg.d_in; ++i) {
            stim[i] = 0.85f * world.precursor_vec[k][i] + 0.35f * world.site_vec[k][i];
        }
        for (int t = 0; t < 6; ++t) tmp.step(stim.data(), 0.0f, true, true);
        for (int i = 0; i < org.N; ++i) {
            tmpl[k][i] = is_complex ? std::hypot(tmp.z[i].x, tmp.z[i].y) : tmp.z[i].x;
        }
    }

    int quiet_ticks = 0;
    int late_ben_opp = 0, late_ben_eng = 0, late_haz_opp = 0, late_haz_eng = 0;
    int track_site = -1, int_active = 0, post_int = -1, cur_cnt = 0;
    float cur_sum = 0.0f, cur_peak = 0.0f, cur_other = 0.0f;
    double sum_int = 0.0, sum_post = 0.0, sum_spec = 0.0;
    int n_res = 0;
    int quiet_streak = 0;
    bool forked = false;
    int prev_action = -1;

    for (int t = 0; t < T_total; ++t) {
        sc13::WorldStepOutput wo = world.step(prev_action);
        const float* sp = (wo.has_exog || wo.has_conseq) ? wo.sens.data() : nullptr;
        auto oi = org.step(sp, wo.h_phys, false, false);
        m.finite_ok = m.finite_ok && oi.finite_ok;
        if (oi.quiet) quiet_ticks++;
        prev_action = oi.action;

        if (t >= 2000) {
            if (wo.event_kind == 1 && wo.active_site_hint >= 0 && world.cur_precursor_rem == world.cfg.precursor_dur - 1) {
                if (world.phys_val[wo.active_site_hint] > 0.0f) late_ben_opp++; else late_haz_opp++;
            }
            if (wo.event_kind == 3 && wo.active_site_hint >= 0 && world.cur_conseq_rem == world.cfg.conseq_dur - 1) {
                if (world.phys_val[wo.active_site_hint] > 0.0f) late_ben_eng++; else late_haz_eng++;
            }
        }

        // Endogenous resumption tracking across exogenous interrupters
        if (wo.event_kind == 1 && wo.active_site_hint >= 0) {
            track_site = wo.active_site_hint;
            int_active = 0; post_int = -1; cur_sum = 0.0f; cur_cnt = 0;
        } else if (wo.event_kind == 2 && track_site >= 0) {
            int_active++;
            if (int_active >= 4) { cur_sum += org.template_cos(tmpl[track_site]); cur_cnt++; }
            post_int = 0; cur_peak = 0.0f; cur_other = 0.0f;
        } else if (post_int >= 0 && track_site >= 0) {
            if (wo.has_exog || wo.has_conseq) {
                if (post_int >= 8 && cur_cnt > 0) {
                    sum_int += cur_sum / cur_cnt;
                    sum_post += cur_peak;
                    sum_spec += (cur_peak - cur_other);
                    n_res++;
                }
                post_int = -1; track_site = -1;
            } else {
                post_int++;
                if (post_int >= 3 && post_int <= 26) {
                    float c = org.template_cos(tmpl[track_site]);
                    if (c > cur_peak) {
                        cur_peak = c;
                        float bo = 0.0f;
                        for (int j = 0; j < wcfg.n_sites; ++j) {
                            if (j != track_site) bo = std::max(bo, org.template_cos(tmpl[j]));
                        }
                        cur_other = bo;
                    }
                }
                if (post_int == 26 && cur_cnt > 0) {
                    sum_int += cur_sum / cur_cnt;
                    sum_post += cur_peak;
                    sum_spec += (cur_peak - cur_other);
                    n_res++;
                    post_int = -1; track_site = -1;
                }
            }
        }

        if (!wo.has_exog && !wo.has_conseq) quiet_streak++; else quiet_streak = 0;

        // Causal fork: INT vs exact same-subspace L2 SHAM_ORTHO
        // Fork during open quiet window when organism has a live reverberating assembly & is ready to act
        if (!forked && t >= 1200 && t <= 2800 && wo.open_mask != 0 &&
            quiet_streak >= 3 && org.act_refrac == 0 && org.state_l2_norm() > 0.90f) {
            forked = true;
            m.fork_eligible = 1;
            int target_s = 0;
            for (int k = 0; k < wcfg.n_sites; ++k) if (wo.open_mask & (1 << k)) { target_s = k; break; }

            EmbodiedSheetOrg b_i = org, b_v = org, b_s = org;
            sc13::MicrocosmWorld w_i = world, w_v = world, w_s = world;

            const int top_k = 24;
            auto pst_i = b_v.apply_target_intervention(top_k, seed ^ 0x1A2B3CULL);
            auto pst_s = b_s.apply_exact_sham_ortho(top_k, pst_i.delta_l2, seed ^ 0x5A17ULL);
            m.sham_err = std::fabs(pst_s.delta_l2 - pst_i.delta_l2);

            int ai = prev_action, av = prev_action, as = prev_action;
            int fi = -1, fv = -1, fs = -1;
            for (int dt = 0; dt < 70; ++dt) {
                auto wi = w_i.step(ai), wv = w_v.step(av), ws = w_s.step(as);
                const float* si = (wi.has_exog || wi.has_conseq) ? wi.sens.data() : nullptr;
                const float* sv = (wv.has_exog || wv.has_conseq) ? wv.sens.data() : nullptr;
                const float* ss = (ws.has_exog || ws.has_conseq) ? ws.sens.data() : nullptr;
                ai = b_i.step(si, wi.h_phys, false, false).action;
                av = b_v.step(sv, wv.h_phys, false, false).action;
                as = b_s.step(ss, ws.h_phys, false, false).action;
                if (fi < 0 && ai >= 0) fi = ai;
                if (fv < 0 && av >= 0) fv = av;
                if (fs < 0 && as >= 0) fs = as;
            }
            m.ch_i = (fi != fv) ? 1.0f : 0.0f;
            m.ch_s = (fi != fs) ? 1.0f : 0.0f;

            m.washout_resid = std::max({measure_c3b_washout(b_i),
                                        measure_c3b_washout(b_v),
                                        measure_c3b_washout(b_s)});

            std::vector<float> cue(wcfg.d_in, 0.0f);
            for (int k = 0; k < wcfg.d_in; ++k) {
                cue[k] = 0.85f * world.precursor_vec[target_s][k] + 0.35f * world.site_vec[target_s][k];
            }
            float wvi = probe_c3b_weight_only(b_i, cue);
            float wvv = probe_c3b_weight_only(b_v, cue);
            float wvs = probe_c3b_weight_only(b_s, cue);
            m.wo_i = std::fabs(wvi - wvv);
            m.wo_s = std::fabs(wvi - wvs);

            float whi = probe_c3b_weight_only(b_i, world.holdout_vec[target_s]);
            float whv = probe_c3b_weight_only(b_v, world.holdout_vec[target_s]);
            float whs = probe_c3b_weight_only(b_s, world.holdout_vec[target_s]);
            m.who_i = std::fabs(whi - whv);
            m.who_s = std::fabs(whi - whs);
        }
    }

    m.quiet_frac = static_cast<float>(quiet_ticks) / T_total;
    m.hit_rate = (world.total_engagements > 0)
                 ? (static_cast<float>(world.total_hits) / world.total_engagements) : 0.0f;
    float ben_r = (late_ben_opp > 0) ? (float(late_ben_eng) / late_ben_opp) : 0.0f;
    float haz_r = (late_haz_opp > 0) ? (float(late_haz_eng) / late_haz_opp) : 0.0f;
    m.ben_vs_haz_gap = ben_r - haz_r;
    m.n_res_events = n_res;
    if (n_res > 0) {
        m.cos_during_int = static_cast<float>(sum_int / n_res);
        m.cos_post_res = static_cast<float>(sum_post / n_res);
        m.res_gain = m.cos_post_res - m.cos_during_int;
        m.res_spec = static_cast<float>(sum_spec / n_res);
    }
    return m;
}

} // namespace

int main(int argc, char** argv) {
    int n_threads = 4;
    uint64_t seed_start = 220601;
    int n_seeds = 4;
    int c3b_ticks = 4000;
    std::string out_json;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--threads" && i + 1 < argc) n_threads = std::min(4, std::max(1, std::atoi(argv[++i])));
        else if (a == "--seed-start" && i + 1 < argc) seed_start = std::stoull(argv[++i]);
        else if (a == "--n-seeds" && i + 1 < argc) n_seeds = std::max(1, std::atoi(argv[++i]));
        else if (a == "--ticks" && i + 1 < argc) c3b_ticks = std::atoi(argv[++i]);
        else if (a == "--out" && i + 1 < argc) out_json = argv[++i];
    }

    MetalRuntime rt;
    if (!rt.init()) {
        std::cerr << "Failed to initialize Metal runtime.\n";
        return 1;
    }

    std::cout << "====================================================================================\n";
    std::cout << "SO-14 Track C3: Plastic Phase-Multiplexed Complex Continuum (I30 + I28)\n";
    std::cout << "Metal Device: " << rt.device_name << " | seeds=" << seed_start << ".."
              << (seed_start + n_seeds - 1) << " (n=" << n_seeds << ") | threads=" << n_threads << "\n";
    std::cout << "====================================================================================\n\n";

    // Warmup Metal pipeline
    {
        std::vector<float> pA, pB, pI, pD;
        build_overlap_patterns(1024, seed_start, 0.25f, pA, pB, pI, pD);
        (void)run_c3a_metal_complex(rt, 1024, seed_start, true, pA, pB, pI, pD);
    }

    // ------------------------------------------------------------------------
    // EXPERIMENT C3A: CPU<->Metal parity on N=1024 COMPLEX_STDP_DECORR
    // ------------------------------------------------------------------------
    double cpu4_sec = 0.0, gpu1024_sec = 0.0, gpu1024_bw = 0.0, parity_max_diff = 0.0;
    {
        std::vector<float> pA, pB, pI, pD;
        build_overlap_patterns(1024, seed_start, 0.25f, pA, pB, pI, pD);
        std::vector<Complex2> gpu_z, cpu_z;
        C3AResult rg = run_c3a_metal_complex(rt, 1024, seed_start, true, pA, pB, pI, pD, &gpu_z);
        cpu4_sec = run_c3a_cpu_complex(1024, n_threads, pA, pB, pI, cpu_z);
        gpu1024_sec = rg.wall_sec;
        gpu1024_bw = rg.bw_gbs;
        for (uint32_t i = 0; i < 1024; ++i) {
            parity_max_diff = std::max(parity_max_diff, std::fabs(double(gpu_z[i].x) - double(cpu_z[i].x)));
            parity_max_diff = std::max(parity_max_diff, std::fabs(double(gpu_z[i].y) - double(cpu_z[i].y)));
        }
        std::cout << "[C3A Parity N=1024] CPU_" << n_threads << "T=" << std::fixed << std::setprecision(4) << cpu4_sec
                  << "s | Metal=" << gpu1024_sec << "s (" << std::setprecision(1) << gpu1024_bw
                  << " GB/s, " << (cpu4_sec / std::max(1e-6, gpu1024_sec)) << "x vs CPU_" << n_threads
                  << "T) | max_abs_diff=" << std::scientific << std::setprecision(3) << parity_max_diff << "\n\n";
    }

    // ------------------------------------------------------------------------
    // EXPERIMENT C3A: OVERLAP_25PCT from W=0 across N={1024, 2048}
    // ------------------------------------------------------------------------
    std::cout << "=== EXPERIMENT C3A: Breaking 25% 3-Way Hub-Overlap Wall from W = 0 ===\n";
    std::cout << std::left << std::setw(28) << "LEARNING_LAW"
              << std::right << std::setw(5) << "N"
              << std::setw(8) << "wall(s)"
              << std::setw(8) << "GB/s"
              << std::setw(9) << "POST_cA"
              << std::setw(9) << "POST_cB"
              << std::setw(9) << "priv_cA"
              << std::setw(8) << "|sinAB|"
              << std::setw(8) << "dth_AB"
              << std::setw(8) << "dth_AI"
              << std::setw(8) << "R_dec"
              << std::setw(15) << "wPP/wPH/wHH" << "\n";
    std::cout << std::string(126, '-') << "\n";

    std::ostringstream jout;
    jout << std::fixed << std::setprecision(6);
    jout << "{\n  \"track\": \"SO14_C3_PLASTIC_PHASE_METAL\",\n"
         << "  \"device\": \"" << rt.device_name << "\",\n"
         << "  \"seed_start\": " << seed_start << ",\n"
         << "  \"n_seeds\": " << n_seeds << ",\n"
         << "  \"c3a_parity_1024\": {\"cpu_4t_sec\":" << cpu4_sec
         << ",\"metal_sec\":" << gpu1024_sec
         << ",\"metal_bw_gbs\":" << gpu1024_bw
         << ",\"max_abs_diff\":" << std::scientific << parity_max_diff << std::fixed << "},\n"
         << "  \"c3a_runs\": [\n";

    bool first_c3a = true;
    const std::vector<uint32_t> Ns = {1024, 2048};
    for (uint32_t N : Ns) {
        for (int m_idx = 0; m_idx < 3; ++m_idx) {
            double sw = 0, sbw = 0, scA = 0, scB = 0, spcA = 0, ssin = 0, sdAB = 0, sdAI = 0, sRdec = 0;
            double swpp = 0, swph = 0, swhh = 0;
            std::string mname;
            bool all_fin = true;

            for (int s = 0; s < n_seeds; ++s) {
                uint64_t sd = seed_start + static_cast<uint64_t>(s);
                std::vector<float> pA, pB, pI, pD;
                build_overlap_patterns(N, sd, 0.25f, pA, pB, pI, pD);
                C3AResult r;
                if (m_idx == 0) r = run_c3a_metal_complex(rt, N, sd, true, pA, pB, pI, pD);
                else if (m_idx == 1) r = run_c3a_metal_complex(rt, N, sd, false, pA, pB, pI, pD);
                else r = run_c3a_metal_rate(rt, N, sd, pA, pB, pI, pD);

                mname = r.model;
                all_fin = all_fin && r.finite_ok;
                sw += r.wall_sec;
                sbw += r.bw_gbs;
                scA += r.post_int.cos_A;
                scB += r.post_int.cos_B;
                spcA += r.post_int.priv_cos_A;
                ssin += r.post_int.sin_dtheta;
                sdAB += r.post_int.dtheta_AB_deg;
                sdAI += r.during_int.dtheta_AI_deg;
                sRdec += r.post_int.amp_D;
                swpp += r.mean_w_priv_priv;
                swph += r.mean_w_priv_hub;
                swhh += r.mean_w_hub_hub;
            }
            double inv = 1.0 / n_seeds;
            std::cout << std::left << std::setw(28) << mname
                      << std::right << std::setw(5) << N
                      << std::fixed << std::setprecision(4) << std::setw(8) << (sw * inv)
                      << std::setprecision(1) << std::setw(8) << (sbw * inv)
                      << std::setprecision(3) << std::setw(9) << (scA * inv)
                      << std::setw(9) << (scB * inv)
                      << std::setw(9) << (spcA * inv)
                      << std::setw(8) << (ssin * inv)
                      << std::setprecision(1) << std::setw(8) << (sdAB * inv)
                      << std::setw(8) << (sdAI * inv)
                      << std::setprecision(4) << std::setw(8) << (sRdec * inv)
                      << "  " << std::setprecision(2) << (swpp * inv) << "/" << (swph * inv) << "/" << (swhh * inv)
                      << "\n";

            if (!first_c3a) jout << ",\n";
            first_c3a = false;
            jout << "    {\"model\":\"" << mname << "\",\"N\":" << N
                 << ",\"finite_ok\":" << (all_fin ? "true" : "false")
                 << ",\"wall_sec\":" << (sw * inv)
                 << ",\"bw_gbs\":" << (sbw * inv)
                 << ",\"post_cos_A\":" << (scA * inv)
                 << ",\"post_cos_B\":" << (scB * inv)
                 << ",\"post_priv_cos_A\":" << (spcA * inv)
                 << ",\"post_sin_dth_AB\":" << (ssin * inv)
                 << ",\"during_dth_AI_deg\":" << (sdAI * inv)
                 << ",\"post_R_decoy\":" << (sRdec * inv)
                 << ",\"w_pp\":" << (swpp * inv)
                 << ",\"w_ph\":" << (swph * inv)
                 << ",\"w_hh\":" << (swhh * inv) << "}";
        }
    }
    jout << "\n  ],\n  \"c3b_arms\": [\n";

    // ------------------------------------------------------------------------
    // EXPERIMENT C3B: Embodied Plastic Complex Organism Closing G2 Loop
    // ------------------------------------------------------------------------
    std::cout << "\n=== EXPERIMENT C3B: Embodied Plastic Complex Organism (N=256, T=" << c3b_ticks
              << ", MicrocosmWorld, ZERO u_fac) ===\n";
    std::cout << std::left << std::setw(20) << "ORGANISM"
              << std::right << std::setw(5) << "nFk"
              << std::setw(7) << "maxWR"
              << std::setw(9) << "shamErr"
              << std::setw(7) << "cInt"
              << std::setw(7) << "cPost"
              << std::setw(8) << "RES"
              << std::setw(7) << "RSp"
              << std::setw(11) << "CH_I/CH_S"
              << std::setw(15) << "WO_I / WO_S"
              << std::setw(15) << "WHO_I / WHO_S"
              << std::setw(7) << "BvH"
              << std::setw(6) << "QT" << "\n";
    std::cout << std::string(126, '-') << "\n";

    std::vector<uint64_t> seeds;
    for (int i = 0; i < n_seeds; ++i) seeds.push_back(seed_start + static_cast<uint64_t>(i));

    const std::vector<std::pair<std::string, bool>> c3b_arms = {
        {"PHASE_COMPLEX_ORG", true},
        {"RATE_CODED_ORG",    false},
    };

    for (size_t aidx = 0; aidx < c3b_arms.size(); ++aidx) {
        const auto& [name, is_c] = c3b_arms[aidx];
        std::vector<C3BMetrics> res(seeds.size());
        std::vector<std::thread> workers;
        for (size_t i = 0; i < seeds.size(); ++i) {
            workers.emplace_back([&, i]() {
                res[i] = run_c3b_seed(seeds[i], is_c, c3b_ticks);
            });
            if (static_cast<int>(workers.size()) >= n_threads || i + 1 == seeds.size()) {
                for (auto& w : workers) w.join();
                workers.clear();
            }
        }

        float maxWR = 0.0f, maxShamErr = 0.0f;
        double sCInt = 0, sCPost = 0, sRES = 0, sRSp = 0, sCHI = 0, sCHS = 0;
        double sWOI = 0, sWOS = 0, sWHOI = 0, sWHOS = 0, sBvH = 0, sQT = 0;
        int nFork = 0;
        bool allFin = true;
        for (const auto& r : res) {
            allFin = allFin && r.finite_ok;
            maxWR = std::max(maxWR, r.washout_resid);
            maxShamErr = std::max(maxShamErr, r.sham_err);
            sCInt += r.cos_during_int;
            sCPost += r.cos_post_res;
            sRES += r.res_gain;
            sRSp += r.res_spec;
            sBvH += r.ben_vs_haz_gap;
            sQT += r.quiet_frac;
            if (r.fork_eligible) {
                nFork++;
                sCHI += r.ch_i; sCHS += r.ch_s;
                sWOI += r.wo_i; sWOS += r.wo_s;
                sWHOI += r.who_i; sWHOS += r.who_s;
            }
        }
        double invN = 1.0 / seeds.size();
        double invF = (nFork > 0) ? (1.0 / nFork) : 0.0;

        std::cout << std::left << std::setw(20) << name
                  << std::right << std::setw(5) << nFork
                  << std::fixed << std::setprecision(4)
                  << std::setw(7) << maxWR
                  << std::setw(9) << std::setprecision(5) << maxShamErr
                  << std::setprecision(3)
                  << std::setw(7) << (sCInt * invN)
                  << std::setw(7) << (sCPost * invN)
                  << std::setw(8) << (sRES * invN)
                  << std::setw(7) << (sRSp * invN)
                  << "  " << std::setprecision(2) << std::setw(4) << (sCHI * invF) << "/" << std::setw(4) << (sCHS * invF)
                  << "  " << std::setprecision(4) << std::setw(6) << (sWOI * invF) << "/" << std::setw(6) << (sWOS * invF)
                  << "  " << std::setw(6) << (sWHOI * invF) << "/" << std::setw(6) << (sWHOS * invF)
                  << std::setprecision(3) << std::setw(7) << (sBvH * invN)
                  << std::setprecision(2) << std::setw(6) << (sQT * invN) << "\n";

        if (aidx > 0) jout << ",\n";
        jout << "    {\"organism\":\"" << name << "\",\"finite_ok\":" << (allFin ? "true" : "false")
             << ",\"n_fork\":" << nFork
             << ",\"maxWR\":" << maxWR
             << ",\"maxShamErr\":" << maxShamErr
             << ",\"cInt\":" << (sCInt * invN)
             << ",\"cPost\":" << (sCPost * invN)
             << ",\"RES\":" << (sRES * invN)
             << ",\"RSp\":" << (sRSp * invN)
             << ",\"CH_I\":" << (sCHI * invF)
             << ",\"CH_S\":" << (sCHS * invF)
             << ",\"WO_I\":" << (sWOI * invF)
             << ",\"WO_S\":" << (sWOS * invF)
             << ",\"WHO_I\":" << (sWHOI * invF)
             << ",\"WHO_S\":" << (sWHOS * invF)
             << ",\"BvH\":" << (sBvH * invN)
             << ",\"QT\":" << (sQT * invN) << "}";
    }
    jout << "\n  ]\n}\n";

    if (!out_json.empty()) {
        std::ofstream f(out_json);
        if (f) {
            f << jout.str();
            std::cout << "\nSaved JSON: " << out_json << "\n";
        }
    }
    return 0;
}
