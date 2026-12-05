#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "metal_bench.hpp"
#include "common.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <sstream>

#if !__has_feature(objc_arc)
#error "metal_bench.mm requires ARC (-fobjc-arc)"
#endif

namespace exp0012 {

namespace {

struct MetalCtx {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> lib = nil;
    id<MTLComputePipelineState> pso_2d = nil;
    id<MTLComputePipelineState> pso_csr = nil;
    std::string init_error;

    bool init() {
        if (device && pso_2d && pso_csr) return true;
        device = MTLCreateSystemDefaultDevice();
        if (!device) {
            init_error = "No Metal device available";
            return false;
        }
        queue = [device newCommandQueue];
        if (!queue) {
            init_error = "Failed to create Metal command queue";
            return false;
        }
        std::ifstream ifs("src/metal_kernels.metal");
        if (!ifs) {
            init_error = "Cannot open src/metal_kernels.metal";
            return false;
        }
        std::stringstream ss;
        ss << ifs.rdbuf();
        NSString* src_str = [NSString stringWithUTF8String:ss.str().c_str()];

        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        if (@available(macOS 15.0, *)) {
            opts.mathMode = MTLMathModeSafe;
            opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
        } else {
            #pragma clang diagnostic push
            #pragma clang diagnostic ignored "-Wdeprecated-declarations"
            opts.fastMathEnabled = NO;
            #pragma clang diagnostic pop
        }

        NSError* err = nil;
        lib = [device newLibraryWithSource:src_str options:opts error:&err];
        if (!lib) {
            init_error = err ? [[err localizedDescription] UTF8String] : "Metal library compile failed";
            return false;
        }

        id<MTLFunction> fn2d = [lib newFunctionWithName:@"rd_2d_step"];
        id<MTLFunction> fncsr = [lib newFunctionWithName:@"rd_csr_step"];
        if (!fn2d || !fncsr) {
            init_error = "Missing Metal kernel functions";
            return false;
        }
        pso_2d = [device newComputePipelineStateWithFunction:fn2d error:&err];
        if (!pso_2d) {
            init_error = err ? [[err localizedDescription] UTF8String] : "PSO 2D failed";
            return false;
        }
        pso_csr = [device newComputePipelineStateWithFunction:fncsr error:&err];
        if (!pso_csr) {
            init_error = err ? [[err localizedDescription] UTF8String] : "PSO CSR failed";
            return false;
        }
        return true;
    }
};

MetalCtx& get_metal_ctx() {
    static MetalCtx ctx;
    return ctx;
}

struct RD2DParams { uint32_t W; uint32_t H; };
struct CSRParams { uint32_t N; };

bool validate_gpu_output(const float* buf, uint64_t N, uint64_t& cksum) {
    bool ok = true;
    uint64_t h = 14695981039346656037ULL;
    // Check finiteness on all elements; sample-hash stride for fast checksum at 15M
    uint64_t stride = (N > 2000000) ? 16 : 1;
    for (uint64_t i = 0; i < N; ++i) {
        float v = buf[i];
        if (!std::isfinite(v)) ok = false;
        if (i % stride == 0) {
            uint32_t bits = 0;
            std::memcpy(&bits, &v, sizeof(bits));
            h ^= bits;
            h *= 1099511628211ULL;
        }
    }
    cksum = h;
    return ok;
}

} // namespace

MetalBenchResult run_metal_2d_bench(uint32_t W, uint32_t H, uint32_t steps, bool check_parity) {
    MetalBenchResult res;
    @autoreleasepool {
        auto& ctx = get_metal_ctx();
        if (!ctx.init()) {
            res.error = ctx.init_error;
            return res;
        }
        res.available = true;
        res.device_name = [[ctx.device name] UTF8String];
        res.recommended_max_working_set = static_cast<uint64_t>([ctx.device recommendedMaxWorkingSetSize]);

        uint64_t N = static_cast<uint64_t>(W) * H;
        uint64_t buf_bytes = N * sizeof(float);
        if (!check_memory_safe(buf_bytes * 4)) {
            res.error = "2D Metal buffers would exceed 40 GiB RSS cap";
            return res;
        }

        id<MTLBuffer> u0 = [ctx.device newBufferWithLength:buf_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> v0 = [ctx.device newBufferWithLength:buf_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> u1 = [ctx.device newBufferWithLength:buf_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> v1 = [ctx.device newBufferWithLength:buf_bytes options:MTLResourceStorageModeShared];
        if (!u0 || !v0 || !u1 || !v1) {
            res.error = "Failed to allocate Metal 2D buffers";
            return res;
        }

        float* up = static_cast<float*>([u0 contents]);
        float* vp = static_cast<float*>([v0 contents]);
        std::memset(up, 0, buf_bytes);
        std::memset(vp, 0, buf_bytes);
        for (uint32_t y = H / 2; y < H; ++y)
            for (uint32_t x = W / 2; x < W; ++x) up[static_cast<uint64_t>(y) * W + x] = 0.85f;
        for (uint32_t y = 0; y < H / 2; ++y)
            for (uint32_t x = W / 2; x < W; ++x) vp[static_cast<uint64_t>(y) * W + x] = 0.50f;

        std::vector<float> cpu_u, cpu_v;
        if (check_parity) {
            cpu_u.assign(up, up + N);
            cpu_v.assign(vp, vp + N);
        }

        RD2DParams params{W, H};
        MTLSize grid = MTLSizeMake(W, H, 1);
        MTLSize tg = MTLSizeMake(16, 16, 1);

        double t0 = now_sec();
        id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:ctx.pso_2d];
        [enc setBytes:&params length:sizeof(params) atIndex:4];

        id<MTLBuffer> cur_u = u0, cur_v = v0, nxt_u = u1, nxt_v = v1;
        for (uint32_t s = 0; s < steps; ++s) {
            [enc setBuffer:cur_u offset:0 atIndex:0];
            [enc setBuffer:cur_v offset:0 atIndex:1];
            [enc setBuffer:nxt_u offset:0 atIndex:2];
            [enc setBuffer:nxt_v offset:0 atIndex:3];
            [enc dispatchThreads:grid threadsPerThreadgroup:tg];
            std::swap(cur_u, nxt_u);
            std::swap(cur_v, nxt_v);
        }
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        double dt = now_sec() - t0;

        // Propagate Metal command status & error (PI §5)
        if ([cmd status] != MTLCommandBufferStatusCompleted) {
            NSError* cerr = [cmd error];
            res.command_ok = false;
            res.error = cerr ? [[cerr localizedDescription] UTF8String] : "Metal command buffer did not complete";
            return res;
        }
        res.command_ok = true;

        const float* gpu_u = static_cast<const float*>([cur_u contents]);
        res.output_finite_ok = validate_gpu_output(gpu_u, N, res.output_checksum);
        if (!res.output_finite_ok) {
            res.error = "Non-finite value detected in Metal 2D output";
        }

        res.wall_sec = dt;
        res.steps_per_sec = steps / std::max(1e-9, dt);
        res.m_node_steps_per_sec = (static_cast<double>(N) * steps) / std::max(1e-9, dt) / 1e6;
        res.m_edge_ops_per_sec = (static_cast<double>(N) * 4.0 * steps) / std::max(1e-9, dt) / 1e6;

        if (check_parity) {
            std::vector<float> un(N), vn(N);
            for (uint32_t s = 0; s < steps; ++s) {
                for (uint32_t y = 0; y < H; ++y) {
                    uint32_t ym = (y + H - 1) % H;
                    uint32_t yp = (y + 1) % H;
                    for (uint32_t x = 0; x < W; ++x) {
                        uint32_t xm = (x + W - 1) % W;
                        uint32_t xp = (x + 1) % W;
                        uint64_t idx = static_cast<uint64_t>(y) * W + x;
                        float uc = cpu_u[idx], vc = cpu_v[idx];
                        float avg = 0.25f * (cpu_u[y * W + xm] + cpu_u[y * W + xp] +
                                             cpu_u[ym * W + x] + cpu_u[yp * W + x]);
                        float lap = avg - uc;
                        float uth = (vc + 0.07f) / 0.78f;
                        float du = 14.0f * uc * (1.0f - uc) * (uc - uth) + 0.85f * lap;
                        float dv = 0.45f * (uc - 0.85f * vc);
                        un[idx] = std::clamp(uc + 0.04f * du, 0.0f, 1.0f);
                        vn[idx] = std::clamp(vc + 0.04f * dv, 0.0f, 1.0f);
                    }
                }
                cpu_u.swap(un);
                cpu_v.swap(vn);
            }
            double max_diff = 0.0;
            for (uint64_t i = 0; i < N; ++i) {
                double d = std::abs(static_cast<double>(gpu_u[i]) - static_cast<double>(cpu_u[i]));
                if (d > max_diff) max_diff = d;
            }
            res.max_abs_diff_vs_cpu = max_diff;
        }
    }
    return res;
}

MetalBenchResult run_metal_csr_bench(uint32_t N, const uint64_t* row_ptr, const uint32_t* src,
                                     uint64_t E, uint32_t steps, bool check_parity) {
    MetalBenchResult res;
    @autoreleasepool {
        auto& ctx = get_metal_ctx();
        if (!ctx.init()) {
            res.error = ctx.init_error;
            return res;
        }
        res.available = true;
        res.device_name = [[ctx.device name] UTF8String];
        res.recommended_max_working_set = static_cast<uint64_t>([ctx.device recommendedMaxWorkingSetSize]);

        uint64_t rp_bytes = static_cast<uint64_t>(N + 1) * sizeof(uint64_t);
        uint64_t src_bytes = E * sizeof(uint32_t);
        uint64_t st_bytes = static_cast<uint64_t>(N) * sizeof(float);
        if (!check_memory_safe(rp_bytes + src_bytes + st_bytes * 4)) {
            res.error = "CSR Metal buffers would exceed 40 GiB RSS cap";
            return res;
        }

        id<MTLBuffer> b_rp = [ctx.device newBufferWithBytes:row_ptr length:rp_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_src = [ctx.device newBufferWithBytes:src length:src_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> u0 = [ctx.device newBufferWithLength:st_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> v0 = [ctx.device newBufferWithLength:st_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> u1 = [ctx.device newBufferWithLength:st_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> v1 = [ctx.device newBufferWithLength:st_bytes options:MTLResourceStorageModeShared];
        if (!b_rp || !b_src || !u0 || !v0 || !u1 || !v1) {
            res.error = "Failed to allocate Metal CSR buffers";
            return res;
        }

        float* up = static_cast<float*>([u0 contents]);
        float* vp = static_cast<float*>([v0 contents]);
        std::memset(up, 0, st_bytes);
        std::memset(vp, 0, st_bytes);
        uint32_t seed_block = std::max(8u, N / 16);
        for (uint32_t i = 0; i < seed_block; ++i) up[i] = 0.85f;
        for (uint32_t i = seed_block; i < std::min(N, seed_block * 2); ++i) vp[i] = 0.50f;

        std::vector<float> cpu_u, cpu_v;
        if (check_parity) {
            cpu_u.assign(up, up + N);
            cpu_v.assign(vp, vp + N);
        }

        CSRParams params{N};
        MTLSize grid = MTLSizeMake(N, 1, 1);
        MTLSize tg = MTLSizeMake(256, 1, 1);

        double t0 = now_sec();
        id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:ctx.pso_csr];
        [enc setBuffer:b_rp offset:0 atIndex:0];
        [enc setBuffer:b_src offset:0 atIndex:1];
        [enc setBytes:&params length:sizeof(params) atIndex:6];

        id<MTLBuffer> cur_u = u0, cur_v = v0, nxt_u = u1, nxt_v = v1;
        for (uint32_t s = 0; s < steps; ++s) {
            [enc setBuffer:cur_u offset:0 atIndex:2];
            [enc setBuffer:cur_v offset:0 atIndex:3];
            [enc setBuffer:nxt_u offset:0 atIndex:4];
            [enc setBuffer:nxt_v offset:0 atIndex:5];
            [enc dispatchThreads:grid threadsPerThreadgroup:tg];
            std::swap(cur_u, nxt_u);
            std::swap(cur_v, nxt_v);
        }
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        double dt = now_sec() - t0;

        if ([cmd status] != MTLCommandBufferStatusCompleted) {
            NSError* cerr = [cmd error];
            res.command_ok = false;
            res.error = cerr ? [[cerr localizedDescription] UTF8String] : "Metal CSR command buffer did not complete";
            return res;
        }
        res.command_ok = true;

        const float* gpu_u = static_cast<const float*>([cur_u contents]);
        res.output_finite_ok = validate_gpu_output(gpu_u, N, res.output_checksum);
        if (!res.output_finite_ok) {
            res.error = "Non-finite value detected in Metal CSR output";
        }

        res.wall_sec = dt;
        res.steps_per_sec = steps / std::max(1e-9, dt);
        res.m_node_steps_per_sec = (static_cast<double>(N) * steps) / std::max(1e-9, dt) / 1e6;
        res.m_edge_ops_per_sec = (static_cast<double>(E) * steps) / std::max(1e-9, dt) / 1e6;

        if (check_parity) {
            std::vector<float> un(N), vn(N);
            for (uint32_t s = 0; s < steps; ++s) {
                for (uint32_t i = 0; i < N; ++i) {
                    uint64_t e0 = row_ptr[i], e1 = row_ptr[i + 1];
                    uint32_t deg = static_cast<uint32_t>(e1 - e0);
                    float inv_d = deg > 0 ? (1.0f / static_cast<float>(deg)) : 0.0f;
                    float nbr_avg = 0.0f;
                    for (uint64_t e = e0; e < e1; ++e) nbr_avg += inv_d * cpu_u[src[e]];
                    float u = cpu_u[i], v = cpu_v[i];
                    float lap = nbr_avg - u;
                    float uth = (v + 0.07f) / 0.78f;
                    float du = 14.0f * u * (1.0f - u) * (u - uth) + 0.85f * lap;
                    float dv = 0.45f * (u - 0.85f * v);
                    un[i] = std::clamp(u + 0.04f * du, 0.0f, 1.0f);
                    vn[i] = std::clamp(v + 0.04f * dv, 0.0f, 1.0f);
                }
                cpu_u.swap(un);
                cpu_v.swap(vn);
            }
            double max_diff = 0.0;
            for (uint32_t i = 0; i < N; ++i) {
                double d = std::abs(static_cast<double>(gpu_u[i]) - static_cast<double>(cpu_u[i]));
                if (d > max_diff) max_diff = d;
            }
            res.max_abs_diff_vs_cpu = max_diff;
        }
    }
    return res;
}

} // namespace exp0012
