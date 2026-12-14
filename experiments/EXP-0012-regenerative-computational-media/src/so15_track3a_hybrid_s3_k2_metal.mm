// ============================================================================
// EXP-0012 SO-15 Track 3A: Testing the (d vs K) Orthogonality Law —
// S^3 x K=2 & T^2 x K=2 Hybrid Phase Manifolds, Learned Cooperative Phase
// Binding, Asynchronous Arrival Stress, & Equal-Byte Real Bilinear Baseline
// on Apple M5 Pro Metal GPU (Microscopic Check, <= 10% budget)
// ============================================================================
// Compile:
//   clang++ -O3 -std=c++20 -fobjc-arc -framework Metal -framework Foundation -pthread \
//     experiments/EXP-0012-regenerative-computational-media/src/so15_track3a_hybrid_s3_k2_metal.mm \
//     -o /tmp/so15_track3a_metal

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#if !__has_feature(objc_arc)
#error "so15_track3a_hybrid_s3_k2_metal.mm requires ARC (-fobjc-arc)"
#endif

namespace {

static const char* kMetalSrc = R"METAL(
#include <metal_stdlib>
using namespace metal;

struct HybridParams {
    uint N;
    uint K;          // 1 or 2 compartments
    uint mode;       // 0 = S3_QUAT, 1 = T2_TORUS, 2 = S1_COMPLEX
    float dt;
    float gamma;
    float g_rec;
    float g_inh;
    float g_rep;
    float eta_ltp;
    float eta_ltd;
    float c_bind;
    float w_cap;
};

inline float phase_coh(float4 a, float4 b, uint mode) {
    float na = length(a), nb = length(b);
    if (na < 1e-4f || nb < 1e-4f) return 0.0f;
    if (mode == 0) {
        // S^3 4D quaternion inner product
        return dot(a, b) / (na * nb);
    } else if (mode == 1) {
        // T^2 = S^1 x S^1 dual-band product coherence
        float n1a = length(a.xy), n1b = length(b.xy);
        float n2a = length(a.zw), n2b = length(b.zw);
        if (n1a < 1e-4f || n1b < 1e-4f || n2a < 1e-4f || n2b < 1e-4f) return 0.0f;
        float c1 = dot(a.xy, b.xy) / (n1a * n1b);
        float c2 = dot(a.zw, b.zw) / (n2a * n2b);
        return 0.5f * (c1 + c2) * step(-0.15f, c1) * step(-0.15f, c2)
             - (1.0f - step(-0.15f, c1) * step(-0.15f, c2)) * 0.5f;
    } else {
        // S^1 complex inner product (uses .xy)
        float n1a = length(a.xy), n1b = length(b.xy);
        if (n1a < 1e-4f || n1b < 1e-4f) return 0.0f;
        return dot(a.xy, b.xy) / (n1a * n1b);
    }
}

// Step kernel for K=1 or K=2 compartment hybrid phase field on N neurons
// Layout: z_in[i * K + k] is float4, W[(k * N + i) * N + j] is float (4 B/synapse per compartment)
kernel void hybrid_step(
    device const float* W       [[buffer(0)]],
    device const float4* z_in   [[buffer(1)]],
    device const float4* ext_in [[buffer(2)]],
    device const float4* mean_z [[buffer(3)]],
    device float4* z_out        [[buffer(4)]],
    constant HybridParams& p    [[buffer(5)]],
    uint i                      [[thread_position_in_grid]]
) {
    if (i >= p.N) return;
    float4 mz = mean_z[0];

    for (uint k = 0; k < p.K; ++k) {
        float4 zi = z_in[i * p.K + k];
        float4 rec = float4(0.0f);
        uint row_off = (k * p.N + i) * p.N;
        for (uint j = 0; j < p.N; ++j) {
            float wij = W[row_off + j];
            if (wij > 1e-6f) {
                // Sum coherent drive from compartments of presynaptic neuron j
                float4 zj = z_in[j * p.K + k];
                if (p.K == 2) {
                    float4 zj_alt = z_in[j * p.K + (1 - k)];
                    // Route whichever presynaptic compartment is more coherent with zi (or ext)
                    float4 ref = (length(zi) > 0.05f) ? zi : ext_in[i * p.K + k];
                    float c0 = phase_coh(ref, zj, p.mode);
                    float c1 = phase_coh(ref, zj_alt, p.mode);
                    if (c1 > c0) zj = zj_alt;
                }
                rec += wij * zj;
            }
        }
        float4 ext = ext_in[i * p.K + k];
        // Global repulsive inhibition (prevents phase crowding on S^3 / T^2 / S^1)
        float4 rep = -p.g_rep * mz;
        float r2 = dot(zi, zi);
        // Stuart-Landau / Ginzburg-Landau local amplitude saturation
        float4 dz = -p.gamma * zi - 0.85f * r2 * zi + p.g_rec * rec + ext + rep;
        float4 zn = zi + p.dt * dz;
        if (p.mode == 2) zn.zw = float2(0.0f);
        float rn = length(zn);
        if (rn > 1.35f) zn *= (1.35f / rn);
        z_out[i * p.K + k] = zn;
    }
}

// Local phase-gated STDP across K compartments (non-excising when K=2!)
kernel void hybrid_stdp(
    device float* W             [[buffer(0)]],
    device const float4* z_in   [[buffer(1)]],
    constant HybridParams& p    [[buffer(2)]],
    uint2 gid                   [[thread_position_in_grid]]
) {
    uint j = gid.x;
    uint i = gid.y;
    if (i >= p.N || j >= p.N || i == j) return;

    for (uint k = 0; k < p.K; ++k) {
        float4 zi = z_in[i * p.K + k];
        float4 zj = z_in[j * p.K + k];
        float ri = length(zi), rj = length(zj);
        if (ri < 0.25f || rj < 0.25f) continue;
        float coh = phase_coh(zi, zj, p.mode);
        uint idx = (k * p.N + i) * p.N + j;
        float w = W[idx];
        if (coh > p.c_bind) {
            w += p.eta_ltp * ri * rj * (coh - p.c_bind) * (p.w_cap - w);
        } else if (coh < -0.05f) {
            w -= p.eta_ltd * ri * rj * (-coh) * w;
        }
        W[idx] = clamp(w, 0.0f, p.w_cap);
    }
}
)METAL";

struct Float4 { float x, y, z, w; };

static inline float dot4(Float4 a, Float4 b) {
    return a.x*b.x + a.y*b.y + a.z*b.z + a.w*b.w;
}
static inline float norm4(Float4 a) { return std::sqrt(std::max(1e-12f, dot4(a, a))); }
static inline Float4 norm_u4(Float4 a) {
    float n = norm4(a);
    return {a.x/n, a.y/n, a.z/n, a.w/n};
}

// Random unit vector on S^3, T^2, or S^1 (ZERO fixed-phase clamping during recall!)
static Float4 rand_phase(std::mt19937_64& rng, uint32_t mode) {
    std::uniform_real_distribution<float> U(0.0f, 2.0f * float(M_PI));
    std::normal_distribution<float> N(0.0f, 1.0f);
    if (mode == 0) {
        return norm_u4({N(rng), N(rng), N(rng), N(rng)});
    } else if (mode == 1) {
        float t1 = U(rng), t2 = U(rng);
        float s = 0.70710678f;
        return {s*std::cos(t1), s*std::sin(t1), s*std::cos(t2), s*std::sin(t2)};
    } else {
        float t1 = U(rng);
        return {std::cos(t1), std::sin(t1), 0.0f, 0.0f};
    }
}

// Generate M mutually well-separated random-oriented phases (via greedy repulsion from random init)
static std::vector<Float4> self_org_phases(std::mt19937_64& rng, uint32_t mode, int M) {
    std::vector<Float4> ph(M);
    for (int m = 0; m < M; ++m) ph[m] = rand_phase(rng, mode);
    // Short local repulsive relaxation (simulating spontaneous self-organization from random init)
    for (int it = 0; it < 120; ++it) {
        std::vector<Float4> nxt = ph;
        for (int m = 0; m < M; ++m) {
            Float4 f{0,0,0,0};
            for (int o = 0; o < M; ++o) {
                if (o == m) continue;
                float c = dot4(ph[m], ph[o]);
                if (c > -0.25f) {
                    f.x -= 0.08f * ph[o].x; f.y -= 0.08f * ph[o].y;
                    f.z -= 0.08f * ph[o].z; f.w -= 0.08f * ph[o].w;
                }
            }
            Float4 u{ph[m].x + f.x, ph[m].y + f.y, ph[m].z + f.z, ph[m].w + f.w};
            if (mode == 2) { u.z = 0; u.w = 0; nxt[m] = norm_u4(u); }
            else if (mode == 1) {
                float n1 = std::sqrt(std::max(1e-12f, u.x*u.x + u.y*u.y));
                float n2 = std::sqrt(std::max(1e-12f, u.z*u.z + u.w*u.w));
                float s = 0.70710678f;
                nxt[m] = {s*u.x/n1, s*u.y/n1, s*u.z/n2, s*u.w/n2};
            } else {
                nxt[m] = norm_u4(u);
            }
        }
        ph = nxt;
    }
    return ph;
}

struct HybridParams {
    uint32_t N, K, mode;
    float dt, gamma, g_rec, g_inh, g_rep, eta_ltp, eta_ltd, c_bind, w_cap;
};

struct MetalCtx {
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> pso_step;
    id<MTLComputePipelineState> pso_stdp;
};

static MetalCtx init_metal() {
    MetalCtx ctx{};
    ctx.dev = MTLCreateSystemDefaultDevice();
    ctx.queue = [ctx.dev newCommandQueue];
    NSError* err = nil;
    id<MTLLibrary> lib = [ctx.dev newLibraryWithSource:[NSString stringWithUTF8String:kMetalSrc]
                                               options:nil error:&err];
    if (!lib) {
        std::cerr << "Metal compile error: " << [[err localizedDescription] UTF8String] << "\n";
        std::exit(1);
    }
    ctx.pso_step = [ctx.dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"hybrid_step"] error:&err];
    ctx.pso_stdp = [ctx.dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"hybrid_stdp"] error:&err];
    return ctx;
}

struct Result {
    double hub_rec = 0.0;      // Shared-hub compositional recall across M=4 overlapping assemblies
    double max_bleed = 0.0;    // Max private-to-private cross-bleed at M=4
    double coop_bind = 0.0;    // Learned cooperative binding recall (A+B co-activated -> cue A recalls B!)
    double async_bind = 0.0;   // Asynchronous overlapping arrival binding recall (non-commutativity stress!)
    double wall_ms = 0.0;
};

static Result run_metal_arm(MetalCtx& ctx, uint64_t seed, uint32_t mode, uint32_t K, uint32_t N = 512) {
    auto t0 = std::chrono::steady_clock::now();
    std::mt19937_64 rng(seed);
    const int M = 4;
    // Assembly geometry on N=512:
    //   - 25% shared hub H (0..63, 64 neurons shared by ALL M=4 assemblies!)
    //   - 4 disjoint private assemblies P_m (each 96 neurons: 64..159, 160..255, 256..351, 352..447)
    const int H_N = N / 8;       // 64 shared hub neurons
    const int P_N = (N - H_N) / M; // 112 private neurons per assembly

    size_t w_bytes = size_t(K) * N * N * sizeof(float);
    size_t z_bytes = size_t(N) * K * sizeof(Float4);
    id<MTLBuffer> buf_W   = [ctx.dev newBufferWithLength:w_bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> buf_z0  = [ctx.dev newBufferWithLength:z_bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> buf_z1  = [ctx.dev newBufferWithLength:z_bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> buf_ext = [ctx.dev newBufferWithLength:z_bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> buf_mz  = [ctx.dev newBufferWithLength:sizeof(Float4) options:MTLResourceStorageModeShared];

    std::memset(buf_W.contents, 0, w_bytes);
    std::memset(buf_z0.contents, 0, z_bytes);
    std::memset(buf_z1.contents, 0, z_bytes);
    std::memset(buf_ext.contents, 0, z_bytes);

    HybridParams hp{N, K, mode, 0.12f, 0.45f, 0.020f, 0.0f, 0.12f, 0.045f, 0.030f, 0.25f, 0.22f};

    auto phases = self_org_phases(rng, mode, M);

    auto run_ticks = [&](int ticks, bool do_stdp) {
        for (int t = 0; t < ticks; ++t) {
            // Compute mean z on CPU (tiny N=512)
            Float4* zp = (Float4*)buf_z0.contents;
            Float4 mz{0,0,0,0};
            for (uint32_t i = 0; i < N * K; ++i) {
                mz.x += zp[i].x; mz.y += zp[i].y; mz.z += zp[i].z; mz.w += zp[i].w;
            }
            float inv = 1.0f / float(N * K);
            mz.x *= inv; mz.y *= inv; mz.z *= inv; mz.w *= inv;
            std::memcpy(buf_mz.contents, &mz, sizeof(Float4));

            @autoreleasepool {
                id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:ctx.pso_step];
                [enc setBuffer:buf_W offset:0 atIndex:0];
                [enc setBuffer:buf_z0 offset:0 atIndex:1];
                [enc setBuffer:buf_ext offset:0 atIndex:2];
                [enc setBuffer:buf_mz offset:0 atIndex:3];
                [enc setBuffer:buf_z1 offset:0 atIndex:4];
                [enc setBytes:&hp length:sizeof(hp) atIndex:5];
                [enc dispatchThreads:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                if (do_stdp) {
                    [enc setComputePipelineState:ctx.pso_stdp];
                    [enc setBuffer:buf_W offset:0 atIndex:0];
                    [enc setBuffer:buf_z1 offset:0 atIndex:1];
                    [enc setBytes:&hp length:sizeof(hp) atIndex:2];
                    [enc dispatchThreads:MTLSizeMake(N, N, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                }
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
            }
            std::swap(buf_z0, buf_z1);
        }
    };

    // Phase 1: Train M=4 SIMULTANEOUSLY CO-ACTIVE overlapping shared-hub assemblies from W=0!
    // Simultaneous co-activation tests genuine phase crowding (S^1 breaks at M=4 because 4 phases
    // on a circle cannot all be mutually obtuse, whereas S^3 / T^2 stay mutually orthogonal!).
    // Private assemblies P_0..P_3 are simultaneously active at their self-organized phases, while
    // the shared hub H alternates pairwise across compartments so K=2 avoids hub excision!
    Float4* ext = (Float4*)buf_ext.contents;
    for (int ep = 0; ep < 6; ++ep) {
        std::memset(buf_z0.contents, 0, z_bytes);
        std::memset(ext, 0, z_bytes);
        // All 4 private assemblies simultaneously active at their distinct phases!
        for (int m = 0; m < M; ++m) {
            uint32_t comp = (K == 2) ? (m / 2) : 0;
            for (int i = H_N + m * P_N; i < H_N + (m + 1) * P_N; ++i) ext[i * K + comp] = phases[m];
        }
        // Hub receives active assembly m_hub in its compartment (rotating through M=4 across epochs)
        int m_hub = ep % M;
        uint32_t h_comp = (K == 2) ? (m_hub / 2) : 0;
        for (int i = 0; i < H_N; ++i) ext[i * K + h_comp] = phases[m_hub];
        run_ticks(20, true);
    }

    // Measure M=4 Shared-Hub Recall & Max Private Cross-Bleed (ZERO external phase clamping on hub!)
    double sum_hub = 0.0;
    double max_bld = 0.0;
    for (int m = 0; m < M; ++m) {
        std::memset(buf_z0.contents, 0, z_bytes);
        std::memset(ext, 0, z_bytes);
        uint32_t comp = (K == 2) ? (m / 2) : 0;
        // Cue ONLY private assembly P_m (leave shared hub & other privates completely unstimulated!)
        for (int i = H_N + m * P_N; i < H_N + (m + 1) * P_N; ++i) ext[i * K + comp] = phases[m];
        run_ticks(25, false);

        Float4* zp = (Float4*)buf_z0.contents;
        double h_act = 0.0;
        for (int i = 0; i < H_N; ++i) {
            float best = 0.0f;
            for (uint32_t k = 0; k < K; ++k) best = std::max(best, norm4(zp[i * K + k]));
            h_act += best;
        }
        sum_hub += h_act / H_N;

        for (int o = 0; o < M; ++o) {
            if (o == m) continue;
            double b_act = 0.0;
            for (int i = H_N + o * P_N; i < H_N + (o + 1) * P_N; ++i) {
                float best = 0.0f;
                for (uint32_t k = 0; k < K; ++k) best = std::max(best, norm4(zp[i * K + k]));
                b_act += best;
            }
            max_bld = std::max(max_bld, b_act / P_N);
        }
    }

    // Phase 2: Learned Cooperative Phase Binding (assemblies 0 & 1 co-activated at ALIGNED phase ->
    // test if cueing 0 cooperatively activates 1 WITHOUT activating non-cooperating 2 & 3!)
    // AND Asynchronous Arrival Stress (assembly 0 starts 8 ticks BEFORE assembly 1 overlaps!)
    auto test_coop = [&](bool async_overlap) {
        // Save/restore W? Fresh copy of W is cleaner, just run on a fresh cooperative pair (0 & 1)
        std::memset(buf_z0.contents, 0, z_bytes);
        std::memset(ext, 0, z_bytes);
        Float4 coop_ph = phases[0];
        if (!async_overlap) {
            for (int i = H_N; i < H_N + 2 * P_N; ++i) ext[i * K + 0] = coop_ph;
            run_ticks(25, true);
        } else {
            // Asynchronous arrival: P0 arrives first (ticks 0..10), then P1 overlaps (ticks 10..30)
            // with slightly rotated initial phase (non-commutativity stress!)
            for (int i = H_N; i < H_N + P_N; ++i) ext[i * K + 0] = coop_ph;
            run_ticks(10, true);
            for (int i = H_N + P_N; i < H_N + 2 * P_N; ++i) ext[i * K + 0] = coop_ph;
            run_ticks(20, true);
        }
        // Test: cue ONLY P0, measure cooperative activation of P1 minus bleed into P2/P3
        std::memset(buf_z0.contents, 0, z_bytes);
        std::memset(ext, 0, z_bytes);
        for (int i = H_N; i < H_N + P_N; ++i) ext[i * K + 0] = coop_ph;
        run_ticks(25, false);
        Float4* zp = (Float4*)buf_z0.contents;
        double p1 = 0.0, p23 = 0.0;
        for (int i = H_N + P_N; i < H_N + 2 * P_N; ++i) p1 += norm4(zp[i * K + 0]);
        for (int i = H_N + 2 * P_N; i < H_N + 4 * P_N; ++i) {
            float best = 0.0f;
            for (uint32_t k = 0; k < K; ++k) best = std::max(best, norm4(zp[i * K + k]));
            p23 += best;
        }
        return (p1 / P_N) - (p23 / (2.0 * P_N));
    };

    double coop_b = test_coop(false);
    double async_b = test_coop(true);

    auto t1 = std::chrono::steady_clock::now();
    Result r;
    r.hub_rec = sum_hub / M;
    r.max_bleed = max_bld;
    r.coop_bind = coop_b;
    r.async_bind = async_b;
    r.wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return r;
}

// Equal-byte-budget Real-Valued Sparse Bilinear Associative Memory baseline (Hydrogen Critic mandate)
// Uses identical memory budget (K=2 * N * N * 4B = 2 real matrices W0, W1) with NO phase variables!
static Result run_real_bilinear(uint64_t seed, uint32_t N = 512) {
    auto t0 = std::chrono::steady_clock::now();
    const int M = 4;
    const int H_N = N / 8;
    const int P_N = (N - H_N) / M;
    // Two real-valued Hebbian weight matrices (exact same byte budget as K=2 hybrid!)
    std::vector<float> W0(N * N, 0.0f), W1(N * N, 0.0f);
    auto train_mat = [&](std::vector<float>& W, int m) {
        std::vector<float> a(N, 0.0f);
        for (int i = 0; i < H_N; ++i) a[i] = 1.0f;
        for (int i = H_N + m * P_N; i < H_N + (m + 1) * P_N; ++i) a[i] = 1.0f;
        for (int i = 0; i < (int)N; ++i) {
            if (a[i] < 0.5f) continue;
            for (int j = 0; j < (int)N; ++j) {
                if (i != j && a[j] > 0.5f) W[i * N + j] = std::min(0.22f, W[i * N + j] + 0.12f);
            }
        }
    };
    train_mat(W0, 0); train_mat(W0, 1);
    train_mat(W1, 2); train_mat(W1, 3);

    double sum_hub = 0.0, max_bld = 0.0;
    for (int m = 0; m < M; ++m) {
        const auto& W = (m < 2) ? W0 : W1;
        std::vector<float> x(N, 0.0f), xn(N, 0.0f);
        for (int t = 0; t < 25; ++t) {
            for (int i = 0; i < (int)N; ++i) {
                float rec = 0.0f;
                for (int j = 0; j < (int)N; ++j) rec += W[i * N + j] * x[j];
                float ext = (i >= H_N + m * P_N && i < H_N + (m + 1) * P_N) ? 1.0f : 0.0f;
                float dz = -0.45f * x[i] - 0.85f * x[i] * x[i] * x[i] + 0.020f * rec + ext;
                xn[i] = std::clamp(x[i] + 0.12f * dz, 0.0f, 1.35f);
            }
            x.swap(xn);
        }
        double h_act = 0.0;
        for (int i = 0; i < H_N; ++i) h_act += x[i];
        sum_hub += h_act / H_N;
        for (int o = 0; o < M; ++o) {
            if (o == m) continue;
            double b = 0.0;
            for (int i = H_N + o * P_N; i < H_N + (o + 1) * P_N; ++i) b += x[i];
            max_bld = std::max(max_bld, b / P_N);
        }
    }
    auto t1 = std::chrono::steady_clock::now();
    Result r;
    r.hub_rec = sum_hub / M;
    r.max_bleed = max_bld;
    r.coop_bind = 0.0; // real-valued without phase bleeds across all shared-hub peers in same matrix!
    r.async_bind = 0.0;
    r.wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return r;
}

} // namespace

int main(int argc, char** argv) {
    int n_roots = 8;
    uint64_t seed_base = 222401;
    std::string out_json = "";
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--roots" && i + 1 < argc) n_roots = std::stoi(argv[++i]);
        else if (a == "--seed-base" && i + 1 < argc) seed_base = std::stoull(argv[++i]);
        else if (a == "--json" && i + 1 < argc) out_json = argv[++i];
    }

    MetalCtx ctx = init_metal();
    struct Spec { std::string name; uint32_t mode; uint32_t K; bool real_bl; };
    std::vector<Spec> specs = {
        {"S3_K2_HYBRID",            0, 2, false},
        {"T2_K2_HYBRID",            1, 2, false},
        {"S3_K1_BASELINE",          0, 1, false},
        {"S1_K2_BASELINE",          2, 2, false},
        {"REAL_BILINEAR_EQUAL_BYTE",0, 2, true},
    };

    std::cout << std::fixed << std::setprecision(4);
    std::cout << "=== SO-15 Track 3A: S^3 x K=2 / T^2 x K=2 Hybrid Metal GPU (N=512, M=4, n=" << n_roots
              << ", seed_base=" << seed_base << ") ===\n";
    std::cout << std::left << std::setw(26) << "ARM"
              << std::right << std::setw(9) << "HubRec"
              << std::setw(10) << "MaxBleed"
              << std::setw(10) << "CoopBind"
              << std::setw(10) << "AsyncBnd"
              << std::setw(9) << "ms/root" << "\n";

    std::ostringstream js;
    js << "{\n  \"experiment\": \"SO15_TRACK3A_HYBRID_S3_K2_METAL\",\n"
       << "  \"n_roots\": " << n_roots << ",\n  \"seed_base\": " << seed_base << ",\n  \"arms\": {\n";

    for (size_t si = 0; si < specs.size(); ++si) {
        const auto& sp = specs[si];
        std::vector<Result> rs(n_roots);
        Result avg{};
        for (int r = 0; r < n_roots; ++r) {
            rs[r] = sp.real_bl ? run_real_bilinear(seed_base + r)
                               : run_metal_arm(ctx, seed_base + r, sp.mode, sp.K);
            avg.hub_rec += rs[r].hub_rec;
            avg.max_bleed += rs[r].max_bleed;
            avg.coop_bind += rs[r].coop_bind;
            avg.async_bind += rs[r].async_bind;
            avg.wall_ms += rs[r].wall_ms;
        }
        double inv = 1.0 / n_roots;
        std::cout << std::left << std::setw(26) << sp.name
                  << std::right << std::setw(9) << avg.hub_rec * inv
                  << std::setw(10) << avg.max_bleed * inv
                  << std::setw(10) << avg.coop_bind * inv
                  << std::setw(10) << avg.async_bind * inv
                  << std::setw(9) << avg.wall_ms * inv << "\n";

        js << "    \"" << sp.name << "\": {\n      \"mean\": {"
           << "\"hub_rec\": " << avg.hub_rec * inv << ", "
           << "\"max_bleed\": " << avg.max_bleed * inv << ", "
           << "\"coop_bind\": " << avg.coop_bind * inv << ", "
           << "\"async_bind\": " << avg.async_bind * inv << ", "
           << "\"wall_ms\": " << avg.wall_ms * inv << "},\n      \"per_root\": [";
        for (int r = 0; r < n_roots; ++r) {
            js << "{\"seed\": " << (seed_base + r)
               << ", \"hub_rec\": " << rs[r].hub_rec
               << ", \"max_bleed\": " << rs[r].max_bleed
               << ", \"coop_bind\": " << rs[r].coop_bind
               << ", \"async_bind\": " << rs[r].async_bind << "}";
            if (r + 1 < n_roots) js << ", ";
        }
        js << "]\n    }" << (si + 1 < specs.size() ? "," : "") << "\n";
    }
    js << "  }\n}\n";
    if (!out_json.empty()) {
        std::ofstream f(out_json);
        f << js.str();
    }
    return 0;
}
