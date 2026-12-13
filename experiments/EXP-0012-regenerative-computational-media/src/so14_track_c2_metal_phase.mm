// ============================================================================
// EXP-0012 SO-14 Track C2: M5 Pro Metal GPU Prototype of I30
// Phase-Multiplexed Complex-Valued Continuum vs Rate-Coded Control
// + Adversarial Stress Tests (25% Overlap + Same-Phase Interrupter)
// ============================================================================
// Compile:
//   clang++ -O3 -std=c++20 -fobjc-arc -framework Metal -framework Foundation \
//     experiments/EXP-0012-regenerative-computational-media/src/so14_track_c2_metal_phase.mm \
//     -o /tmp/so14_track_c2_metal_phase
// ============================================================================

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#if !__has_feature(objc_arc)
#error "so14_track_c2_metal_phase.mm requires ARC (-fobjc-arc)"
#endif

namespace {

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
};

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
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        z_mean_out[0] = sdata[0] / float(p.N);
    }
}

kernel void phase_complex_step(
    device const float* W        [[buffer(0)]],
    device const float2* z_in    [[buffer(1)]],
    device const float2* ext_in  [[buffer(2)]],
    device const float2* z_mean  [[buffer(3)]],
    device float2* z_out         [[buffer(4)]],
    constant StepParams& p       [[buffer(5)]],
    uint i                       [[thread_position_in_grid]]
) {
    if (i >= p.N) return;
    const uint N = p.N;
    float2 h = float2(0.0f, 0.0f);
    for (uint j = 0; j < N; j += 4) {
        float w0 = W[(j + 0) * N + i];
        float w1 = W[(j + 1) * N + i];
        float w2 = W[(j + 2) * N + i];
        float w3 = W[(j + 3) * N + i];
        float2 z0 = z_in[j + 0];
        float2 z1 = z_in[j + 1];
        float2 z2 = z_in[j + 2];
        float2 z3 = z_in[j + 3];
        h.x = fma(w0, z0.x, fma(w1, z1.x, fma(w2, z2.x, fma(w3, z3.x, h.x))));
        h.y = fma(w0, z0.y, fma(w1, z1.y, fma(w2, z2.y, fma(w3, z3.y, h.y))));
    }
    float2 zi = z_in[i];
    float2 zb = z_mean[0];
    float2 ext = ext_in[i] * p.ext_scale;
    float r2 = zi.x * zi.x + zi.y * zi.y;
    float r = sqrt(r2);
    float inh_gate = r / (r + 0.15f);

    float dx = -p.gamma * zi.x - p.omega0 * zi.y + p.g_rec * h.x - p.g_inh * inh_gate * zb.x - p.beta * r2 * zi.x + ext.x;
    float dy = -p.gamma * zi.y + p.omega0 * zi.x + p.g_rec * h.y - p.g_inh * inh_gate * zb.y - p.beta * r2 * zi.y + ext.y;

    float2 zn = zi + p.dt * float2(dx, dy);
    float r_new = length(zn);
    if (r_new > 3.0f) zn *= (3.0f / r_new);
    z_out[i] = zn;
}

kernel void reduce_mean_rate(
    device const float* a_in   [[buffer(0)]],
    device float* a_mean_out   [[buffer(1)]],
    constant StepParams& p     [[buffer(2)]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint tg_size               [[threads_per_threadgroup]]
) {
    threadgroup float sdata[256];
    float acc = 0.0f;
    for (uint i = tid; i < p.N; i += tg_size) {
        acc += a_in[i];
    }
    sdata[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        a_mean_out[0] = sdata[0] / float(p.N);
    }
}

kernel void rate_coded_step(
    device const float* W        [[buffer(0)]],
    device const float* a_in     [[buffer(1)]],
    device const float* ext_in   [[buffer(2)]],
    device const float* a_mean   [[buffer(3)]],
    device float* a_out          [[buffer(4)]],
    constant StepParams& p       [[buffer(5)]],
    uint i                       [[thread_position_in_grid]]
) {
    if (i >= p.N) return;
    const uint N = p.N;
    float h = 0.0f;
    for (uint j = 0; j < N; j += 4) {
        float w0 = W[(j + 0) * N + i];
        float w1 = W[(j + 1) * N + i];
        float w2 = W[(j + 2) * N + i];
        float w3 = W[(j + 3) * N + i];
        h = fma(w0, a_in[j + 0], fma(w1, a_in[j + 1], fma(w2, a_in[j + 2], fma(w3, a_in[j + 3], h))));
    }
    float ai = a_in[i];
    float ab = a_mean[0];
    float ext = ext_in[i] * p.ext_scale;
    float inh_gate = ai / (ai + 0.15f);
    float da = -p.gamma * ai + p.g_rec * h - p.g_inh * inh_gate * ab - p.beta * (ai * ai) * ai + ext;
    a_out[i] = clamp(ai + p.dt * da, 0.0f, 3.0f);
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
};

struct Complex2 {
    float x = 0.0f;
    float y = 0.0f;
};

struct Rng64 {
    uint64_t s = 0x9e3779b97f4a7c15ULL;
    explicit Rng64(uint64_t seed = 1) : s(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
    uint64_t next_u64() {
        s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
        return s * 0x2545F4914F6CDD1DULL;
    }
};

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
    double theta_A_rad = 0.0;
};

struct EvalResult {
    std::string regime;
    std::string model;
    uint32_t N = 0;
    uint32_t T = 2000;
    uint64_t seed = 0;
    double wall_sec = 0.0;
    double bw_gbs = 0.0;
    bool finite_ok = true;
    PhaseSnapshot s_after_A;      // t = 499
    PhaseSnapshot s_after_AB;     // t = 1199
    PhaseSnapshot s_during_int;   // t = 1349
    PhaseSnapshot s_post_int;     // t = 1999
};

struct MetalRuntime {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLComputePipelineState> pso_red_c = nil;
    id<MTLComputePipelineState> pso_step_c = nil;
    id<MTLComputePipelineState> pso_red_r = nil;
    id<MTLComputePipelineState> pso_step_r = nil;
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
            if (!fn) return nil;
            NSError* perr = nil;
            return [device newComputePipelineStateWithFunction:fn error:&perr];
        };
        pso_red_c = make_pso(@"reduce_mean_complex");
        pso_step_c = make_pso(@"phase_complex_step");
        pso_red_r = make_pso(@"reduce_mean_rate");
        pso_step_r = make_pso(@"rate_coded_step");
        return pso_red_c && pso_step_c && pso_red_r && pso_step_r;
    }
};

// Build symmetric associative matrix W for 4 assemblies (A, B, I, D_decoy),
// each of total size M = N / 8.
// overlap_frac = 0.0 -> strictly disjoint.
// overlap_frac = 0.25 -> M_ov = M/4 neurons are SHARED across ALL THREE of A, B, and I,
//                        while 3*M/4 neurons are private to each! D remains disjoint decoy.
void build_assemblies(uint32_t N, uint64_t seed, float overlap_frac,
                      std::vector<float>& W,
                      std::vector<float>& pA,
                      std::vector<float>& pB,
                      std::vector<float>& pI,
                      std::vector<float>& pD) {
    const uint32_t M = N / 8;
    const uint32_t M_ov = static_cast<uint32_t>(std::round(M * overlap_frac));
    const uint32_t M_priv = M - M_ov;

    std::vector<uint32_t> perm(N);
    for (uint32_t i = 0; i < N; ++i) perm[i] = i;
    Rng64 rng(seed);
    for (uint32_t i = N - 1; i > 0; --i) {
        uint32_t j = static_cast<uint32_t>(rng.next_u64() % (i + 1));
        std::swap(perm[i], perm[j]);
    }
    pA.assign(N, 0.0f);
    pB.assign(N, 0.0f);
    pI.assign(N, 0.0f);
    pD.assign(N, 0.0f);

    uint32_t cursor = 0;
    // Shared hub neurons belong to A, B, and I simultaneously
    std::vector<uint32_t> idxA, idxB, idxI, idxD;
    for (uint32_t k = 0; k < M_ov; ++k) {
        uint32_t u = perm[cursor++];
        pA[u] = 1.0f; pB[u] = 1.0f; pI[u] = 1.0f;
        idxA.push_back(u); idxB.push_back(u); idxI.push_back(u);
    }
    for (uint32_t k = 0; k < M_priv; ++k) { uint32_t u = perm[cursor++]; pA[u] = 1.0f; idxA.push_back(u); }
    for (uint32_t k = 0; k < M_priv; ++k) { uint32_t u = perm[cursor++]; pB[u] = 1.0f; idxB.push_back(u); }
    for (uint32_t k = 0; k < M_priv; ++k) { uint32_t u = perm[cursor++]; pI[u] = 1.0f; idxI.push_back(u); }
    for (uint32_t k = 0; k < M; ++k)      { uint32_t u = perm[cursor++]; pD[u] = 1.0f; idxD.push_back(u); }

    W.assign(static_cast<size_t>(N) * N, 0.0f);
    const float invM = 1.0f / static_cast<float>(M);
    auto add_outer = [&](const std::vector<uint32_t>& idx) {
        for (uint32_t i : idx) {
            size_t row = static_cast<size_t>(i) * N;
            for (uint32_t j : idx) {
                if (i != j) W[row + j] += invM;
            }
        }
    };
    add_outer(idxA);
    add_outer(idxB);
    add_outer(idxI);
    add_outer(idxD);
    // Cap shared-hub pairwise weights at 1/M (Hebbian synaptic saturation) so overlapping
    // hub doesn't get 3x unbounded self-excitation relative to private units!
    for (float& w : W) {
        if (w > invM) w = invM;
    }
}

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
    s.theta_A_rad = thA;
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

struct Segment {
    int n_ticks;
    int ext_kind; // 0=quiet, 1=A, 2=B, 3=I
    float scale;
};

static const std::vector<Segment> kSchedule = {
    {200, 1, 1.0f},
    {300, 0, 0.0f}, // -> s_after_A (t=499)
    {200, 2, 1.0f},
    {500, 0, 0.0f}, // -> s_after_AB (t=1199)
    {150, 3, 1.6f}, // -> s_during_int (t=1349)
    {650, 0, 0.0f}, // -> s_post_int (t=1999)
};

StepParams default_params(uint32_t N) {
    StepParams p;
    p.N = N;
    p.dt = 0.05f;
    p.gamma = 0.35f;
    p.omega0 = 0.15f;
    p.g_rec = 1.15f;
    p.g_inh = 3.20f;
    p.beta = 0.45f;
    p.ext_scale = 0.0f;
    return p;
}

EvalResult run_metal_complex(MetalRuntime& rt, uint32_t N, uint64_t seed,
                             const std::string& regime, bool adv_same_phase_int,
                             const std::vector<float>& W,
                             const std::vector<float>& pA,
                             const std::vector<float>& pB,
                             const std::vector<float>& pI,
                             const std::vector<float>& pD,
                             std::vector<Complex2>* final_z_out = nullptr) {
    EvalResult res;
    res.regime = regime;
    res.model = "PHASE_COMPLEX_FIELD";
    res.N = N;
    res.T = 2000;
    res.seed = seed;

    @autoreleasepool {
        const size_t w_bytes = static_cast<size_t>(N) * N * sizeof(float);
        const size_t z_bytes = static_cast<size_t>(N) * sizeof(Complex2);

        id<MTLBuffer> bW = [rt.device newBufferWithBytes:W.data() length:w_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bZ0 = [rt.device newBufferWithLength:z_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bZ1 = [rt.device newBufferWithLength:z_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bMean = [rt.device newBufferWithLength:sizeof(Complex2) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bExt0 = [rt.device newBufferWithLength:z_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bExtA = [rt.device newBufferWithLength:z_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bExtB = [rt.device newBufferWithLength:z_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bExtI = [rt.device newBufferWithLength:z_bytes options:MTLResourceStorageModeShared];

        std::memset([bZ0 contents], 0, z_bytes);
        std::memset([bZ1 contents], 0, z_bytes);
        std::memset([bExt0 contents], 0, z_bytes);

        auto* eA = static_cast<Complex2*>([bExtA contents]);
        auto* eB = static_cast<Complex2*>([bExtB contents]);
        auto* eI = static_cast<Complex2*>([bExtI contents]);
        const float thA = 0.0f;
        const float thB = static_cast<float>(0.5 * M_PI);
        const float thI_default = static_cast<float>(1.25 * M_PI);
        for (uint32_t i = 0; i < N; ++i) {
            eA[i] = {pA[i] * std::cos(thA), pA[i] * std::sin(thA)};
            eB[i] = {pB[i] * std::cos(thB), pB[i] * std::sin(thB)};
            eI[i] = {pI[i] * std::cos(thI_default), pI[i] * std::sin(thI_default)};
        }

        id<MTLBuffer> extBufs[4] = {bExt0, bExtA, bExtB, bExtI};
        id<MTLBuffer> curZ = bZ0, nxtZ = bZ1;
        MTLSize gridStep = MTLSizeMake(N, 1, 1);
        MTLSize tgStep = MTLSizeMake(256, 1, 1);
        MTLSize gridRed = MTLSizeMake(256, 1, 1);
        MTLSize tgRed = MTLSizeMake(256, 1, 1);

        StepParams p = default_params(N);
        auto t0 = std::chrono::steady_clock::now();

        for (size_t seg_idx = 0; seg_idx < kSchedule.size(); ++seg_idx) {
            const auto& seg = kSchedule[seg_idx];
            // Adversarial same-phase interrupter: inject I at A's EXACT live phase at t=1199!
            if (seg_idx == 4 && adv_same_phase_int) {
                float thI_adv = static_cast<float>(res.s_after_AB.theta_A_rad);
                for (uint32_t i = 0; i < N; ++i) {
                    eI[i] = {pI[i] * std::cos(thI_adv), pI[i] * std::sin(thI_adv)};
                }
            }

            p.ext_scale = seg.scale;
            id<MTLCommandBuffer> cmd = [rt.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

            for (int step = 0; step < seg.n_ticks; ++step) {
                [enc setComputePipelineState:rt.pso_red_c];
                [enc setBuffer:curZ offset:0 atIndex:0];
                [enc setBuffer:bMean offset:0 atIndex:1];
                [enc setBytes:&p length:sizeof(p) atIndex:2];
                [enc dispatchThreads:gridRed threadsPerThreadgroup:tgRed];

                [enc setComputePipelineState:rt.pso_step_c];
                [enc setBuffer:bW offset:0 atIndex:0];
                [enc setBuffer:curZ offset:0 atIndex:1];
                [enc setBuffer:extBufs[seg.ext_kind] offset:0 atIndex:2];
                [enc setBuffer:bMean offset:0 atIndex:3];
                [enc setBuffer:nxtZ offset:0 atIndex:4];
                [enc setBytes:&p length:sizeof(p) atIndex:5];
                [enc dispatchThreads:gridStep threadsPerThreadgroup:tgStep];

                std::swap(curZ, nxtZ);
            }
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];

            const auto* zp = static_cast<const Complex2*>([curZ contents]);
            if (seg_idx == 1) res.s_after_A = measure_complex(zp, N, pA, pB, pI, pD);
            else if (seg_idx == 3) res.s_after_AB = measure_complex(zp, N, pA, pB, pI, pD);
            else if (seg_idx == 4) res.s_during_int = measure_complex(zp, N, pA, pB, pI, pD);
            else if (seg_idx == 5) res.s_post_int = measure_complex(zp, N, pA, pB, pI, pD);
        }

        res.wall_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        const double bytes_per_step = double(w_bytes) + 3.0 * double(z_bytes);
        res.bw_gbs = (bytes_per_step * res.T) / (std::max(1e-9, res.wall_sec) * 1e9);

        const auto* zp = static_cast<const Complex2*>([curZ contents]);
        for (uint32_t i = 0; i < N; ++i) {
            if (!std::isfinite(zp[i].x) || !std::isfinite(zp[i].y)) res.finite_ok = false;
        }
        if (final_z_out) final_z_out->assign(zp, zp + N);
    }
    return res;
}

EvalResult run_metal_rate(MetalRuntime& rt, uint32_t N, uint64_t seed,
                          const std::string& regime,
                          const std::vector<float>& W,
                          const std::vector<float>& pA,
                          const std::vector<float>& pB,
                          const std::vector<float>& pI,
                          const std::vector<float>& pD) {
    EvalResult res;
    res.regime = regime;
    res.model = "RATE_CODED_CONTROL";
    res.N = N;
    res.T = 2000;
    res.seed = seed;

    @autoreleasepool {
        const size_t w_bytes = static_cast<size_t>(N) * N * sizeof(float);
        const size_t a_bytes = static_cast<size_t>(N) * sizeof(float);

        id<MTLBuffer> bW = [rt.device newBufferWithBytes:W.data() length:w_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bA0 = [rt.device newBufferWithLength:a_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bA1 = [rt.device newBufferWithLength:a_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bMean = [rt.device newBufferWithLength:sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bExt0 = [rt.device newBufferWithLength:a_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bExtA = [rt.device newBufferWithBytes:pA.data() length:a_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bExtB = [rt.device newBufferWithBytes:pB.data() length:a_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bExtI = [rt.device newBufferWithBytes:pI.data() length:a_bytes options:MTLResourceStorageModeShared];

        std::memset([bA0 contents], 0, a_bytes);
        std::memset([bA1 contents], 0, a_bytes);
        std::memset([bExt0 contents], 0, a_bytes);

        id<MTLBuffer> extBufs[4] = {bExt0, bExtA, bExtB, bExtI};
        id<MTLBuffer> curA = bA0, nxtA = bA1;
        MTLSize gridStep = MTLSizeMake(N, 1, 1);
        MTLSize tgStep = MTLSizeMake(256, 1, 1);
        MTLSize gridRed = MTLSizeMake(256, 1, 1);
        MTLSize tgRed = MTLSizeMake(256, 1, 1);

        StepParams p = default_params(N);
        auto t0 = std::chrono::steady_clock::now();

        for (size_t seg_idx = 0; seg_idx < kSchedule.size(); ++seg_idx) {
            const auto& seg = kSchedule[seg_idx];
            p.ext_scale = seg.scale;
            id<MTLCommandBuffer> cmd = [rt.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

            for (int step = 0; step < seg.n_ticks; ++step) {
                [enc setComputePipelineState:rt.pso_red_r];
                [enc setBuffer:curA offset:0 atIndex:0];
                [enc setBuffer:bMean offset:0 atIndex:1];
                [enc setBytes:&p length:sizeof(p) atIndex:2];
                [enc dispatchThreads:gridRed threadsPerThreadgroup:tgRed];

                [enc setComputePipelineState:rt.pso_step_r];
                [enc setBuffer:bW offset:0 atIndex:0];
                [enc setBuffer:curA offset:0 atIndex:1];
                [enc setBuffer:extBufs[seg.ext_kind] offset:0 atIndex:2];
                [enc setBuffer:bMean offset:0 atIndex:3];
                [enc setBuffer:nxtA offset:0 atIndex:4];
                [enc setBytes:&p length:sizeof(p) atIndex:5];
                [enc dispatchThreads:gridStep threadsPerThreadgroup:tgStep];

                std::swap(curA, nxtA);
            }
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];

            const auto* ap = static_cast<const float*>([curA contents]);
            if (seg_idx == 1) res.s_after_A = measure_rate(ap, N, pA, pB, pI, pD);
            else if (seg_idx == 3) res.s_after_AB = measure_rate(ap, N, pA, pB, pI, pD);
            else if (seg_idx == 4) res.s_during_int = measure_rate(ap, N, pA, pB, pI, pD);
            else if (seg_idx == 5) res.s_post_int = measure_rate(ap, N, pA, pB, pI, pD);
        }

        res.wall_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        const double bytes_per_step = double(w_bytes) + 3.0 * double(a_bytes);
        res.bw_gbs = (bytes_per_step * res.T) / (std::max(1e-9, res.wall_sec) * 1e9);

        const auto* ap = static_cast<const float*>([curA contents]);
        for (uint32_t i = 0; i < N; ++i) {
            if (!std::isfinite(ap[i])) res.finite_ok = false;
        }
    }
    return res;
}

double run_cpu_complex(uint32_t N, int n_threads,
                       const std::vector<float>& W,
                       const std::vector<float>& pA,
                       const std::vector<float>& pB,
                       const std::vector<float>& pI,
                       std::vector<Complex2>& final_z) {
    std::vector<Complex2> curZ(N), nxtZ(N);
    std::vector<Complex2> e0(N), eA(N), eB(N), eI(N);
    const float thA = 0.0f, thB = static_cast<float>(0.5 * M_PI), thI = static_cast<float>(1.25 * M_PI);
    for (uint32_t i = 0; i < N; ++i) {
        eA[i] = {pA[i] * std::cos(thA), pA[i] * std::sin(thA)};
        eB[i] = {pB[i] * std::cos(thB), pB[i] * std::sin(thB)};
        eI[i] = {pI[i] * std::cos(thI), pI[i] * std::sin(thI)};
    }
    const std::vector<Complex2>* exts[4] = {&e0, &eA, &eB, &eI};
    StepParams p = default_params(N);

    auto t0 = std::chrono::steady_clock::now();
    for (const auto& seg : kSchedule) {
        p.ext_scale = seg.scale;
        const auto& ext_v = *exts[seg.ext_kind];
        for (int step = 0; step < seg.n_ticks; ++step) {
            float mx = 0.0f, my = 0.0f;
            for (uint32_t i = 0; i < N; ++i) { mx += curZ[i].x; my += curZ[i].y; }
            mx /= float(N); my /= float(N);

            auto worker = [&](uint32_t i0, uint32_t i1) {
                for (uint32_t i = i0; i < i1; ++i) {
                    const float* wrow = &W[static_cast<size_t>(i) * N];
                    float hx = 0.0f, hy = 0.0f;
                    for (uint32_t j = 0; j < N; j += 4) {
                        hx = std::fma(wrow[j+0], curZ[j+0].x, std::fma(wrow[j+1], curZ[j+1].x, std::fma(wrow[j+2], curZ[j+2].x, std::fma(wrow[j+3], curZ[j+3].x, hx))));
                        hy = std::fma(wrow[j+0], curZ[j+0].y, std::fma(wrow[j+1], curZ[j+1].y, std::fma(wrow[j+2], curZ[j+2].y, std::fma(wrow[j+3], curZ[j+3].y, hy))));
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
                    if (rn > 3.0f) { float s = 3.0f / rn; nx *= s; ny *= s; }
                    nxtZ[i] = {nx, ny};
                }
            };

            if (n_threads <= 1) {
                worker(0, N);
            } else {
                std::vector<std::thread> ths;
                uint32_t chunk = (N + n_threads - 1) / n_threads;
                for (int t = 0; t < n_threads; ++t) {
                    uint32_t i0 = t * chunk;
                    uint32_t i1 = std::min(N, i0 + chunk);
                    if (i0 < i1) ths.emplace_back(worker, i0, i1);
                }
                for (auto& th : ths) th.join();
            }
            curZ.swap(nxtZ);
        }
    }
    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    final_z = curZ;
    return dt;
}

std::string snap_json(const PhaseSnapshot& s) {
    std::ostringstream o;
    o << std::fixed << std::setprecision(5);
    o << "{\"cos_A\":" << s.cos_A << ",\"cos_B\":" << s.cos_B
      << ",\"priv_cos_A\":" << s.priv_cos_A << ",\"priv_cos_B\":" << s.priv_cos_B
      << ",\"R_A\":" << s.amp_A << ",\"R_B\":" << s.amp_B
      << ",\"R_I\":" << s.amp_I << ",\"R_decoy\":" << s.amp_D
      << ",\"sin_dth_AB\":" << s.sin_dtheta
      << ",\"dth_AB_deg\":" << s.dtheta_AB_deg
      << ",\"dth_AI_deg\":" << s.dtheta_AI_deg << "}";
    return o.str();
}

} // namespace

int main(int argc, char** argv) {
    int n_threads = 4;
    uint64_t seed_start = 220101;
    int n_seeds = 4;
    std::string out_json;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--threads" && i + 1 < argc) n_threads = std::min(4, std::max(1, std::atoi(argv[++i])));
        else if (a == "--seed-start" && i + 1 < argc) seed_start = std::stoull(argv[++i]);
        else if (a == "--n-seeds" && i + 1 < argc) n_seeds = std::max(1, std::atoi(argv[++i]));
        else if (a == "--out" && i + 1 < argc) out_json = argv[++i];
    }

    MetalRuntime rt;
    if (!rt.init()) {
        std::cerr << "Failed to initialize Metal runtime.\n";
        return 1;
    }

    std::cout << "=== SO-14 Track C2: I30 Phase-Multiplexed Continuum + Adversarial Stress Tests ===\n";
    std::cout << "Metal Device: " << rt.device_name << " | seeds=" << seed_start << ".."
              << (seed_start + n_seeds - 1) << " (n=" << n_seeds << ")\n\n";

    // Warmup GPU shader pipeline (not timed)
    {
        std::vector<float> W, pA, pB, pI, pD;
        build_assemblies(1024, seed_start, 0.0f, W, pA, pB, pI, pD);
        (void)run_metal_complex(rt, 1024, seed_start, "WARMUP", false, W, pA, pB, pI, pD);
    }

    struct RegimeSpec {
        std::string name;
        float overlap_frac;
        bool adv_same_phase;
    };
    const std::vector<RegimeSpec> regimes = {
        {"DISJOINT_ORTHOGONAL", 0.00f, false},
        {"OVERLAP_25PCT",       0.25f, false},
        {"ADV_SAME_PHASE_INT",  0.00f, true},
    };

    std::ostringstream jout;
    jout << std::fixed << std::setprecision(6);
    jout << "{\n  \"track\": \"SO14_C2_METAL_PHASE\",\n"
         << "  \"device\": \"" << rt.device_name << "\",\n"
         << "  \"seed_start\": " << seed_start << ",\n"
         << "  \"n_seeds\": " << n_seeds << ",\n";

    // CPU vs Metal parity & speedup on N=1024 DISJOINT_ORTHOGONAL (seed_start)
    double cpu1_sec = 0, cpu4_sec = 0, gpu1024_sec = 0, gpu1024_bw = 0, parity_max_diff = 0;
    {
        std::vector<float> W, pA, pB, pI, pD;
        build_assemblies(1024, seed_start, 0.0f, W, pA, pB, pI, pD);
        std::vector<Complex2> gpu_z, cpu_z1, cpu_z4;
        EvalResult rg = run_metal_complex(rt, 1024, seed_start, "DISJOINT_ORTHOGONAL", false, W, pA, pB, pI, pD, &gpu_z);
        cpu1_sec = run_cpu_complex(1024, 1, W, pA, pB, pI, cpu_z1);
        cpu4_sec = run_cpu_complex(1024, n_threads, W, pA, pB, pI, cpu_z4);
        gpu1024_sec = rg.wall_sec;
        gpu1024_bw = rg.bw_gbs;
        for (uint32_t i = 0; i < 1024; ++i) {
            parity_max_diff = std::max(parity_max_diff, std::fabs(double(gpu_z[i].x) - double(cpu_z1[i].x)));
            parity_max_diff = std::max(parity_max_diff, std::fabs(double(gpu_z[i].y) - double(cpu_z1[i].y)));
        }
        std::cout << "[N=1024 Parity & Speedup] CPU_1T=" << std::fixed << std::setprecision(4) << cpu1_sec
                  << "s | CPU_" << n_threads << "T=" << cpu4_sec << "s | Metal=" << gpu1024_sec
                  << "s (" << std::setprecision(1) << gpu1024_bw << " GB/s, "
                  << (cpu1_sec / gpu1024_sec) << "x vs 1T, " << (cpu4_sec / gpu1024_sec) << "x vs " << n_threads
                  << "T) | max_abs_diff=" << std::scientific << std::setprecision(3) << parity_max_diff << "\n\n";
    }

    jout << "  \"parity_1024\": {\"cpu_1t_sec\":" << cpu1_sec << ",\"cpu_4t_sec\":" << cpu4_sec
         << ",\"metal_sec\":" << gpu1024_sec << ",\"metal_bw_gbs\":" << gpu1024_bw
         << ",\"max_abs_diff\":" << std::scientific << parity_max_diff << std::fixed << "},\n"
         << "  \"runs\": [\n";

    std::cout << std::left << std::setw(21) << "REGIME"
              << std::setw(14) << "MODEL"
              << std::right << std::setw(5) << "N"
              << std::setw(8) << "wall(s)"
              << std::setw(8) << "GB/s"
              << std::setw(8) << "AB_cA"
              << std::setw(8) << "AB_cB"
              << std::setw(9) << "POST_cA"
              << std::setw(9) << "POST_cB"
              << std::setw(9) << "pA/pB"
              << std::setw(9) << "sinAB"
              << std::setw(9) << "dAI(deg)"
              << std::setw(7) << "R_dec" << "\n";
    std::cout << std::string(126, '-') << "\n";

    bool first_json = true;
    for (uint32_t N : {1024u, 4096u}) {
        for (const auto& reg : regimes) {
            for (bool is_complex : {true, false}) {
                double sum_wall = 0, sum_bw = 0;
                double ab_cA = 0, ab_cB = 0, post_cA = 0, post_cB = 0, post_pcA = 0, post_pcB = 0;
                double post_sinAB = 0, post_dAI = 0, max_decoy = 0;
                bool all_fin = true;
                std::vector<EvalResult> seed_res;

                for (int s = 0; s < n_seeds; ++s) {
                    uint64_t seed = seed_start + static_cast<uint64_t>(s);
                    std::vector<float> W, pA, pB, pI, pD;
                    build_assemblies(N, seed + N * 17ULL, reg.overlap_frac, W, pA, pB, pI, pD);
                    EvalResult r = is_complex
                        ? run_metal_complex(rt, N, seed, reg.name, reg.adv_same_phase, W, pA, pB, pI, pD)
                        : run_metal_rate(rt, N, seed, reg.name, W, pA, pB, pI, pD);
                    seed_res.push_back(r);
                    all_fin = all_fin && r.finite_ok;
                    sum_wall += r.wall_sec;
                    sum_bw += r.bw_gbs;
                    ab_cA += r.s_after_AB.cos_A;
                    ab_cB += r.s_after_AB.cos_B;
                    post_cA += r.s_post_int.cos_A;
                    post_cB += r.s_post_int.cos_B;
                    post_pcA += r.s_post_int.priv_cos_A;
                    post_pcB += r.s_post_int.priv_cos_B;
                    post_sinAB += r.s_post_int.sin_dtheta;
                    post_dAI += r.s_post_int.dtheta_AI_deg;
                    max_decoy = std::max({max_decoy, double(r.s_after_A.amp_D), double(r.s_after_AB.amp_D),
                                          double(r.s_during_int.amp_D), double(r.s_post_int.amp_D)});
                }

                double inv = 1.0 / n_seeds;
                std::cout << std::left << std::setw(21) << reg.name
                          << std::setw(14) << (is_complex ? "PHASE_COMPLEX" : "RATE_CONTROL")
                          << std::right << std::setw(5) << N
                          << std::fixed << std::setprecision(4) << std::setw(8) << (sum_wall * inv)
                          << std::setprecision(1) << std::setw(8) << (sum_bw * inv)
                          << std::setprecision(3)
                          << std::setw(8) << (ab_cA * inv)
                          << std::setw(8) << (ab_cB * inv)
                          << std::setw(9) << (post_cA * inv)
                          << std::setw(9) << (post_cB * inv)
                          << " " << std::setprecision(2) << std::setw(3) << (post_pcA * inv) << "/" << std::setw(4) << (post_pcB * inv)
                          << std::setprecision(3) << std::setw(9) << (post_sinAB * inv)
                          << std::setprecision(1) << std::setw(9) << (post_dAI * inv)
                          << std::setprecision(3) << std::setw(7) << max_decoy
                          << (all_fin ? "" : " [NON-FINITE]") << "\n";

                if (!first_json) jout << ",\n";
                first_json = false;
                jout << "    {\"regime\":\"" << reg.name << "\",\"model\":\""
                     << (is_complex ? "PHASE_COMPLEX_FIELD" : "RATE_CODED_CONTROL")
                     << "\",\"N\":" << N << ",\"finite_all\":" << (all_fin ? "true" : "false")
                     << ",\"mean_wall_sec\":" << (sum_wall * inv)
                     << ",\"mean_bw_gbs\":" << (sum_bw * inv)
                     << ",\"ab_cos_A\":" << (ab_cA * inv) << ",\"ab_cos_B\":" << (ab_cB * inv)
                     << ",\"post_cos_A\":" << (post_cA * inv) << ",\"post_cos_B\":" << (post_cB * inv)
                     << ",\"post_priv_cos_A\":" << (post_pcA * inv) << ",\"post_priv_cos_B\":" << (post_pcB * inv)
                     << ",\"post_sin_dth_AB\":" << (post_sinAB * inv)
                     << ",\"post_dth_AI_deg\":" << (post_dAI * inv)
                     << ",\"max_R_decoy\":" << max_decoy
                     << ",\"seed0_post\":" << snap_json(seed_res[0].s_post_int) << "}";
            }
        }
    }
    jout << "\n  ]\n}\n";

    if (!out_json.empty()) {
        std::ofstream ofs(out_json);
        if (!ofs) {
            std::cerr << "Failed to write JSON to " << out_json << "\n";
            return 1;
        }
        ofs << jout.str();
        std::cout << "\nWrote JSON report to " << out_json << "\n";
    }
    return 0;
}
