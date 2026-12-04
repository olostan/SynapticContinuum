#if !__has_feature(objc_arc)
#error "c3f_metal.mm MUST be compiled with -fobjc-arc to prevent Metal buffer ownership leaks!"
#endif

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "c3f_metal.hpp"
#include "rng.h"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace c3f {

struct MetalEngine::Impl {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> library = nil;
    id<MTLComputePipelineState> pso_f1_pair = nil;
    id<MTLComputePipelineState> pso_f1_mig = nil;
    id<MTLComputePipelineState> pso_f3_pair = nil;
    id<MTLComputePipelineState> pso_f3_post_mut = nil;
    id<MTLComputePipelineState> pso_wp02_pair = nil;
    id<MTLComputePipelineState> pso_wp02_cell = nil;
    MetalDeviceInfo info{};
};

MetalEngine::MetalEngine() : impl_(new Impl()) {}

MetalEngine::~MetalEngine() {
    delete impl_;
}

bool MetalEngine::initialize(const std::string& metal_source_path, std::string& err_out) {
    @autoreleasepool {
        impl_->device = MTLCreateSystemDefaultDevice();
        if (!impl_->device) {
            err_out = "No Metal device available";
            return false;
        }
        impl_->queue = [impl_->device newCommandQueue];
        if (!impl_->queue) {
            err_out = "Failed to create MTLCommandQueue";
            return false;
        }

        std::ifstream ifs(metal_source_path);
        if (!ifs) {
            err_out = "Failed to open Metal source: " + metal_source_path;
            return false;
        }
        std::ostringstream oss;
        oss << ifs.rdbuf();
        NSString* src = [NSString stringWithUTF8String:oss.str().c_str()];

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

        NSError* error = nil;
        impl_->library = [impl_->device newLibraryWithSource:src options:opts error:&error];
        if (!impl_->library) {
            err_out = error ? std::string([[error localizedDescription] UTF8String]) : "Unknown MSL compile error";
            return false;
        }

        auto make_pso = [&](NSString* fn_name) -> id<MTLComputePipelineState> {
            id<MTLFunction> fn = [impl_->library newFunctionWithName:fn_name];
            if (!fn) {
                err_out = "Missing MSL kernel function: " + std::string([fn_name UTF8String]);
                return nil;
            }
            NSError* pso_err = nil;
            id<MTLComputePipelineState> pso = [impl_->device newComputePipelineStateWithFunction:fn error:&pso_err];
            if (!pso) {
                err_out = pso_err ? std::string([[pso_err localizedDescription] UTF8String]) : "PSO creation error";
                return nil;
            }
            return pso;
        };

        impl_->pso_f1_pair = make_pso(@"f1_bff_pair_kernel");
        if (!impl_->pso_f1_pair) return false;
        impl_->pso_f1_mig = make_pso(@"f1_spatial_migrate_kernel");
        if (!impl_->pso_f1_mig) return false;
        impl_->pso_f3_pair = make_pso(@"f3_pair_phase_kernel");
        if (!impl_->pso_f3_pair) return false;
        impl_->pso_f3_post_mut = make_pso(@"f3_post_mutate_kernel");
        if (!impl_->pso_f3_post_mut) return false;
        impl_->pso_wp02_pair = make_pso(@"wp02_pair_phase_kernel");
        if (!impl_->pso_wp02_pair) return false;
        impl_->pso_wp02_cell = make_pso(@"wp02_cell_step_kernel");
        if (!impl_->pso_wp02_cell) return false;

        impl_->info.name = std::string([[impl_->device name] UTF8String]);
        impl_->info.recommended_max_working_set_bytes = [impl_->device recommendedMaxWorkingSetSize];
        impl_->info.max_buffer_length = [impl_->device maxBufferLength];
        impl_->info.max_threads_per_threadgroup = static_cast<uint32_t>([impl_->pso_f1_pair maxTotalThreadsPerThreadgroup]);
        impl_->info.max_threadgroup_memory_bytes = static_cast<uint32_t>([impl_->device maxThreadgroupMemoryLength]);
        impl_->info.thread_execution_width = static_cast<uint32_t>([impl_->pso_f1_pair threadExecutionWidth]);
        impl_->info.unified_memory = [impl_->device hasUnifiedMemory];
        impl_->info.initialized = true;
        return true;
    }
}

MetalDeviceInfo MetalEngine::device_info() const {
    return impl_->info;
}

uint64_t MetalEngine::current_allocated_bytes() const {
    if (!impl_ || !impl_->device) return 0;
    return static_cast<uint64_t>([impl_->device currentAllocatedSize]);
}

void MetalEngine::run_f1_epochs(F1State& st, uint64_t num_epochs, uint32_t epochs_per_cmdbuf, uint32_t tg_size_req) {
    if (num_epochs == 0) return;
    if (epochs_per_cmdbuf < 1) epochs_per_cmdbuf = 1;

    @autoreleasepool {
        const uint32_t n_cells = st.n_cells;
        const uint32_t max_pairs = n_cells / 2;
        const uint32_t max_tg = std::min<uint32_t>(256u, static_cast<uint32_t>([impl_->pso_f1_pair maxTotalThreadsPerThreadgroup]));
        const uint32_t tg_size = std::clamp<uint32_t>(tg_size_req, 1u, max_tg);
        const uint32_t num_tgs = (max_pairs + tg_size - 1) / tg_size;
        const size_t counter_elems = static_cast<size_t>(num_tgs) * F1C_COUNT;

        id<MTLBuffer> buf_tapes = [impl_->device newBufferWithBytes:st.tapes.data()
                                                             length:st.tapes.size()
                                                            options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_prov = [impl_->device newBufferWithBytes:st.prov.data()
                                                            length:st.prov.size() * sizeof(F1Prov)
                                                           options:MTLResourceStorageModeShared];

        // Double-buffered in-flight pair index buffers and 64-bit TG counter buffers
        id<MTLBuffer> buf_pairs[2];
        id<MTLBuffer> buf_mig_pairs[2];
        id<MTLBuffer> buf_counters[2];
        for (int b = 0; b < 2; ++b) {
            buf_pairs[b] = [impl_->device newBufferWithLength:static_cast<size_t>(epochs_per_cmdbuf) * n_cells * sizeof(uint32_t)
                                                      options:MTLResourceStorageModeShared];
            buf_mig_pairs[b] = [impl_->device newBufferWithLength:static_cast<size_t>(epochs_per_cmdbuf) * n_cells * sizeof(uint32_t)
                                                          options:MTLResourceStorageModeShared];
            buf_counters[b] = [impl_->device newBufferWithLength:counter_elems * sizeof(uint64_t)
                                                         options:MTLResourceStorageModeShared];
            std::memset([buf_counters[b] contents], 0, counter_elems * sizeof(uint64_t));
        }

        dispatch_semaphore_t inflight_sem = dispatch_semaphore_create(2);
        id<MTLCommandBuffer> pending_cb[2] = {nil, nil};
        uint32_t pending_epochs[2] = {0, 0};

        auto retire_slot = [&](int slot) {
            if (pending_cb[slot] != nil) {
                [pending_cb[slot] waitUntilCompleted];
                if ([pending_cb[slot] status] != MTLCommandBufferStatusCompleted) {
                    throw std::runtime_error("Metal F1 command buffer failed");
                }
                const uint64_t* cptr = static_cast<const uint64_t*>([buf_counters[slot] contents]);
                for (uint32_t tg = 0; tg < num_tgs; ++tg) {
                    const uint64_t* row = cptr + static_cast<size_t>(tg) * F1C_COUNT;
                    st.telem.ops += row[F1C_OPS];
                    st.telem.steps += row[F1C_STEPS];
                    st.telem.bracket_scans += row[F1C_BRACKET_SCANS];
                    st.telem.fuel_exhaust += row[F1C_FUEL_EXHAUST];
                    st.telem.effective_edits += row[F1C_EFFECTIVE_EDITS];
                    st.telem.changed_tapes += row[F1C_CHANGED_TAPES];
                    st.telem.mutations += row[F1C_MUTATIONS];
                    st.telem.migrations += row[F1C_MIGRATIONS];
                }
                std::memset([buf_counters[slot] contents], 0, counter_elems * sizeof(uint64_t));
                pending_cb[slot] = nil;
                pending_epochs[slot] = 0;
            }
        };

        std::vector<uint32_t> tmp_pairs;
        std::vector<uint32_t> tmp_mig;
        uint64_t done = 0;
        int slot = 0;

        while (done < num_epochs) {
            uint32_t chunk = static_cast<uint32_t>(std::min<uint64_t>(epochs_per_cmdbuf, num_epochs - done));
            dispatch_semaphore_wait(inflight_sem, DISPATCH_TIME_FOREVER);
            retire_slot(slot);

            uint32_t* pairs_base = static_cast<uint32_t*>([buf_pairs[slot] contents]);
            uint32_t* mig_base = static_cast<uint32_t*>([buf_mig_pairs[slot] contents]);

            id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            for (uint32_t k = 0; k < chunk; ++k) {
                uint64_t cur_epoch = st.epoch;
                uint32_t phase = 0;
                uint64_t ep_seed = cubff_seed_fn(st.seed, cur_epoch);

                if (!st.spatial_mode) {
                    f1_cubff_shuffle(n_cells, st.seed, cur_epoch, tmp_pairs);
                } else {
                    phase = select_permuted_phase(st.seed, cur_epoch, 8);
                    f1_build_moore_pairs(st.grid_w, st.grid_h, phase, st.seed, cur_epoch, st.randomize_orient, tmp_pairs);
                }
                uint32_t n_pairs = static_cast<uint32_t>(tmp_pairs.size() / 2);
                std::memcpy(pairs_base + static_cast<size_t>(k) * n_cells, tmp_pairs.data(), tmp_pairs.size() * sizeof(uint32_t));

                SimParamsGPU gp{};
                gp.n_cells = n_cells;
                gp.grid_w = st.grid_w;
                gp.grid_h = st.grid_h;
                gp.fuel = st.fuel;
                gp.epoch_lo = static_cast<uint32_t>(cur_epoch & 0xFFFFFFFFULL);
                gp.epoch_hi = static_cast<uint32_t>(cur_epoch >> 32);
                gp.phase = phase;
                gp.mutation_prob_u30 = st.mutation_prob_u30;
                gp.seed_lo = static_cast<uint32_t>(st.seed & 0xFFFFFFFFULL);
                gp.seed_hi = static_cast<uint32_t>(st.seed >> 32);
                gp.seed_epoch_lo = static_cast<uint32_t>(ep_seed & 0xFFFFFFFFULL);
                gp.seed_epoch_hi = static_cast<uint32_t>(ep_seed >> 32);
                gp.variant_flags = (st.bff_heads ? kFlagBffHeads : 0u)
                                 | (st.spatial_mode ? kFlagSpatial : 0u)
                                 | (st.enable_telemetry ? kFlagEnableTelem : 0u)
                                 | (st.randomize_orient ? kFlagRandomizeOrient : 0u);
                gp.mig_prob_u32 = st.mig_prob_u32;
                gp.mut_prob_u32 = st.mut_prob_u32;
                gp.num_pairs = n_pairs;

                [enc setComputePipelineState:impl_->pso_f1_pair];
                [enc setBuffer:buf_tapes offset:0 atIndex:0];
                [enc setBuffer:buf_prov offset:0 atIndex:1];
                [enc setBuffer:buf_pairs[slot] offset:static_cast<size_t>(k) * n_cells * sizeof(uint32_t) atIndex:2];
                [enc setBytes:&gp length:sizeof(gp) atIndex:3];
                [enc setBuffer:buf_counters[slot] offset:0 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(num_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg_size, 1, 1)];

                if (st.spatial_mode && st.mig_prob_u32 > 0) {
                    uint32_t mig_phase = (phase + 1u) & 7u;
                    f1_build_moore_pairs(st.grid_w, st.grid_h, mig_phase, st.seed, cur_epoch, false, tmp_mig);
                    std::memcpy(mig_base + static_cast<size_t>(k) * n_cells, tmp_mig.data(), tmp_mig.size() * sizeof(uint32_t));
                    gp.phase = mig_phase;
                    gp.num_pairs = static_cast<uint32_t>(tmp_mig.size() / 2);

                    [enc setComputePipelineState:impl_->pso_f1_mig];
                    [enc setBuffer:buf_tapes offset:0 atIndex:0];
                    [enc setBuffer:buf_prov offset:0 atIndex:1];
                    [enc setBuffer:buf_mig_pairs[slot] offset:static_cast<size_t>(k) * n_cells * sizeof(uint32_t) atIndex:2];
                    [enc setBytes:&gp length:sizeof(gp) atIndex:3];
                    [enc setBuffer:buf_counters[slot] offset:0 atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(num_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg_size, 1, 1)];
                }

                st.telem.epochs++;
                st.telem.encounters += n_pairs;
                st.epoch++;
            }

            [enc endEncoding];
            [cb addCompletedHandler:^(id<MTLCommandBuffer>) {
                dispatch_semaphore_signal(inflight_sem);
            }];
            [cb commit];
            pending_cb[slot] = cb;
            pending_epochs[slot] = chunk;

            done += chunk;
            slot ^= 1;
        }

        // Wait for both slots and retire final counters
        retire_slot(0);
        retire_slot(1);

        std::memcpy(st.tapes.data(), [buf_tapes contents], st.tapes.size());
        std::memcpy(st.prov.data(), [buf_prov contents], st.prov.size() * sizeof(F1Prov));
    }
}

void MetalEngine::run_f3_epochs(F3State& st, uint64_t num_epochs, uint32_t epochs_per_cmdbuf, int fixed_phase, uint32_t tg_size_req) {
    if (num_epochs == 0) return;
    if (epochs_per_cmdbuf < 1) epochs_per_cmdbuf = 1;

    @autoreleasepool {
        const uint32_t n_cells = st.n_cells;
        const uint32_t max_tg = std::min<uint32_t>(256u, static_cast<uint32_t>([impl_->pso_f3_pair maxTotalThreadsPerThreadgroup]));
        const uint32_t tg_size = std::clamp<uint32_t>(tg_size_req, 1u, max_tg);
        const uint32_t num_tgs_cell = (n_cells + tg_size - 1) / tg_size;
        const size_t counter_elems = static_cast<size_t>(num_tgs_cell) * F3C_COUNT;

        id<MTLBuffer> buf_act = [impl_->device newBufferWithBytes:st.act.data()
                                                           length:st.act.size() * sizeof(float)
                                                          options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_ops = [impl_->device newBufferWithBytes:st.ops.data()
                                                           length:st.ops.size() * sizeof(uint32_t)
                                                          options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_theta = [impl_->device newBufferWithBytes:st.theta.data()
                                                             length:st.theta.size() * sizeof(float)
                                                            options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_meta = [impl_->device newBufferWithBytes:st.meta.data()
                                                            length:st.meta.size() * sizeof(CellMetaF3)
                                                           options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_bank = [impl_->device newBufferWithBytes:st.bank_fp32.data()
                                                            length:st.bank_fp32.size() * sizeof(float)
                                                           options:MTLResourceStorageModeShared];

        // Precompute the 4 static von Neumann pair tables once
        id<MTLBuffer> buf_vn_pairs[4];
        uint32_t vn_num_pairs[4];
        for (uint32_t p = 0; p < 4; ++p) {
            std::vector<uint32_t> pairs;
            f3_build_vn_pairs(st.grid_w, st.grid_h, p, st.open_boundary, pairs);
            vn_num_pairs[p] = static_cast<uint32_t>(pairs.size() / 2);
            buf_vn_pairs[p] = [impl_->device newBufferWithBytes:pairs.data()
                                                         length:std::max<size_t>(pairs.size() * sizeof(uint32_t), 16)
                                                        options:MTLResourceStorageModeShared];
        }

        id<MTLBuffer> buf_counters[2];
        for (int b = 0; b < 2; ++b) {
            buf_counters[b] = [impl_->device newBufferWithLength:counter_elems * sizeof(uint64_t)
                                                         options:MTLResourceStorageModeShared];
            std::memset([buf_counters[b] contents], 0, counter_elems * sizeof(uint64_t));
        }

        dispatch_semaphore_t inflight_sem = dispatch_semaphore_create(2);
        id<MTLCommandBuffer> pending_cb[2] = {nil, nil};

        auto retire_slot = [&](int slot) {
            if (pending_cb[slot] != nil) {
                [pending_cb[slot] waitUntilCompleted];
                if ([pending_cb[slot] status] != MTLCommandBufferStatusCompleted) {
                    throw std::runtime_error("Metal F3 command buffer failed");
                }
                const uint64_t* cptr = static_cast<const uint64_t*>([buf_counters[slot] contents]);
                for (uint32_t tg = 0; tg < num_tgs_cell; ++tg) {
                    const uint64_t* row = cptr + static_cast<size_t>(tg) * F3C_COUNT;
                    st.telem.r_debit += row[F3C_R_DEBIT];
                    st.telem.r_dissip += row[F3C_R_DISSIP];
                    st.telem.r_inflow += row[F3C_R_INFLOW];
                    st.telem.r_overflow += row[F3C_R_OVERFLOW];
                    st.telem.clip_count += row[F3C_CLIP_COUNT];
                    st.telem.write_attempts += row[F3C_WRITE_ATTEMPTS];
                    st.telem.write_commits += row[F3C_WRITE_COMMITS];
                    st.telem.mut_param_ops += row[F3C_MUT_PARAM_OPS];
                    st.telem.diffuse_ops += row[F3C_DIFFUSE_OPS];
                    st.telem.proj_lr_ops += row[F3C_PROJ_LR_OPS];
                    st.telem.post_mutations += row[F3C_POST_MUTATIONS];
                    st.telem.safety_flags |= row[F3C_SAFETY_FLAGS];
                    st.telem.clipped_delta_micro += row[F3C_CLIPPED_DELTA_MILLI];
                    st.telem.effective_slot_edits += row[F3C_EFFECTIVE_SLOT_EDITS];
                    st.telem.destructive_writes += row[F3C_DESTRUCTIVE_WRITES];
                    st.telem.constructive_writes += row[F3C_CONSTRUCTIVE_WRITES];
                }
                std::memset([buf_counters[slot] contents], 0, counter_elems * sizeof(uint64_t));
                pending_cb[slot] = nil;
            }
        };

        uint64_t done = 0;
        int slot = 0;

        while (done < num_epochs) {
            uint32_t chunk = static_cast<uint32_t>(std::min<uint64_t>(epochs_per_cmdbuf, num_epochs - done));
            dispatch_semaphore_wait(inflight_sem, DISPATCH_TIME_FOREVER);
            retire_slot(slot);

            id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            for (uint32_t k = 0; k < chunk; ++k) {
                uint64_t cur_epoch = st.epoch;
                uint32_t phase = (fixed_phase >= 0)
                    ? (static_cast<uint32_t>(fixed_phase) & 3u)
                    : select_permuted_phase(st.seed, cur_epoch, 4);
                uint32_t n_pairs = vn_num_pairs[phase];
                uint32_t num_tgs_pair = (n_pairs + tg_size - 1) / tg_size;

                SimParamsGPU gp{};
                gp.n_cells = n_cells;
                gp.grid_w = st.grid_w;
                gp.grid_h = st.grid_h;
                gp.epoch_lo = static_cast<uint32_t>(cur_epoch & 0xFFFFFFFFULL);
                gp.epoch_hi = static_cast<uint32_t>(cur_epoch >> 32);
                gp.phase = phase;
                gp.seed_lo = static_cast<uint32_t>(st.seed & 0xFFFFFFFFULL);
                gp.seed_hi = static_cast<uint32_t>(st.seed >> 32);
                gp.variant_flags = (st.mutable_ops ? kFlagMutableOps : 0u)
                                 | (st.open_boundary ? kFlagOpenBoundary : 0u)
                                 | (st.act_clamp ? kFlagActClamp : 0u)
                                 | (st.enable_telemetry ? kFlagEnableTelem : 0u);
                gp.mut_prob_u32 = st.mut_prob_u32;
                gp.num_pairs = n_pairs;

                if (n_pairs > 0) {
                    [enc setComputePipelineState:impl_->pso_f3_pair];
                    [enc setBuffer:buf_act offset:0 atIndex:0];
                    [enc setBuffer:buf_ops offset:0 atIndex:1];
                    [enc setBuffer:buf_theta offset:0 atIndex:2];
                    [enc setBuffer:buf_meta offset:0 atIndex:3];
                    [enc setBuffer:buf_bank offset:0 atIndex:4];
                    [enc setBuffer:buf_vn_pairs[phase] offset:0 atIndex:5];
                    [enc setBytes:&gp length:sizeof(gp) atIndex:6];
                    [enc setBuffer:buf_counters[slot] offset:0 atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(num_tgs_pair, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg_size, 1, 1)];
                }

                if (st.mutable_ops && st.mut_prob_u32 > 0) {
                    [enc setComputePipelineState:impl_->pso_f3_post_mut];
                    [enc setBuffer:buf_ops offset:0 atIndex:0];
                    [enc setBuffer:buf_theta offset:0 atIndex:1];
                    [enc setBytes:&gp length:sizeof(gp) atIndex:2];
                    [enc setBuffer:buf_counters[slot] offset:0 atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(num_tgs_cell, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg_size, 1, 1)];
                }

                st.telem.epochs++;
                st.telem.encounters += n_pairs;
                st.epoch++;
            }

            [enc endEncoding];
            [cb addCompletedHandler:^(id<MTLCommandBuffer>) {
                dispatch_semaphore_signal(inflight_sem);
            }];
            [cb commit];
            pending_cb[slot] = cb;

            done += chunk;
            slot ^= 1;
        }

        retire_slot(0);
        retire_slot(1);

        std::memcpy(st.act.data(), [buf_act contents], st.act.size() * sizeof(float));
        std::memcpy(st.ops.data(), [buf_ops contents], st.ops.size() * sizeof(uint32_t));
        std::memcpy(st.theta.data(), [buf_theta contents], st.theta.size() * sizeof(float));
        std::memcpy(st.meta.data(), [buf_meta contents], st.meta.size() * sizeof(CellMetaF3));
    }
}

struct alignas(16) Wp02ParamsGPU {
    uint32_t n_cells;
    uint32_t grid_w;
    uint32_t grid_h;
    uint32_t num_pairs;
    uint32_t epoch_lo;
    uint32_t epoch_hi;
    uint32_t phase;
    uint32_t law;
    uint32_t seed_lo;
    uint32_t seed_hi;
    uint32_t ablation_flags;
    uint32_t r3_base_mut_u32;
    float ext_err_receptor[4];
};

static constexpr uint32_t kWp02CntStride = 20u;

void MetalEngine::run_wp02_world_ticks(Wp02State& st, uint64_t num_world_ticks, uint32_t tg_size_req) {
    if (num_world_ticks == 0) return;
    if (st.law == LAW_R0_ORIG_F3) {
        // R0 uses exact WP-01 F3 kernel + world ticks + external sensory forecast scoring
        for (uint64_t t = 0; t < num_world_ticks; ++t) {
            float ext_pred[4] = {};
            wp02_read_receptor_pred_patch(st, ext_pred);
            wp02_commit_predictions(st);
            float prev_rec[4];
            for (int c = 0; c < 4; ++c) prev_rec[c] = st.world.last_rec[c];
            float motor = wp02_read_motor_patch(st);
            float rec[4] = {};
            touch_world_step(st.world, motor, st.world_mode, rec);
            wp02_score_external_prediction(st, ext_pred, rec, prev_rec);
            wp02_inject_receptor_patch(st, rec);
            run_f3_epochs(st.f3, st.epochs_per_world_tick, st.epochs_per_world_tick, -1, tg_size_req);
            st.wp02_telem.world_ticks++;
        }
        return;
    }

    @autoreleasepool {
        F3State& f3 = st.f3;
        const uint32_t n_cells = f3.n_cells;
        const uint32_t max_tg = std::min<uint32_t>(256u, static_cast<uint32_t>([impl_->pso_wp02_cell maxTotalThreadsPerThreadgroup]));
        const uint32_t tg_size = std::clamp<uint32_t>(tg_size_req, 1u, max_tg);
        const uint32_t num_tgs_cell = (n_cells + tg_size - 1) / tg_size;
        const size_t counter_elems = static_cast<size_t>(num_tgs_cell) * kWp02CntStride;

        // Keep ALL WP-02 state resident in unified shared buffers across the entire num_world_ticks call!
        id<MTLBuffer> buf_act = [impl_->device newBufferWithBytes:f3.act.data() length:f3.act.size() * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_ops = [impl_->device newBufferWithBytes:f3.ops.data() length:f3.ops.size() * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_theta = [impl_->device newBufferWithBytes:f3.theta.data() length:f3.theta.size() * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_meta = [impl_->device newBufferWithBytes:f3.meta.data() length:f3.meta.size() * sizeof(CellMetaF3) options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_bank = [impl_->device newBufferWithBytes:f3.bank_fp32.data() length:f3.bank_fp32.size() * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_h = [impl_->device newBufferWithBytes:st.h.data() length:st.h.size() * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_m = [impl_->device newBufferWithBytes:st.m.data() length:st.m.size() * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_pred = [impl_->device newBufferWithBytes:st.pred_prev.data() length:st.pred_prev.size() * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_cnt = [impl_->device newBufferWithLength:counter_elems * sizeof(uint64_t) options:MTLResourceStorageModeShared];

        id<MTLBuffer> buf_vn[4];
        uint32_t vn_np[4];
        for (uint32_t p = 0; p < 4; ++p) {
            std::vector<uint32_t> pairs;
            f3_build_vn_pairs(f3.grid_w, f3.grid_h, p, f3.open_boundary, pairs);
            vn_np[p] = static_cast<uint32_t>(pairs.size() / 2);
            buf_vn[p] = [impl_->device newBufferWithBytes:pairs.data() length:std::max<size_t>(pairs.size() * sizeof(uint32_t), 16) options:MTLResourceStorageModeShared];
        }

        float* act_ptr = static_cast<float*>([buf_act contents]);
        float* pred_ptr = static_cast<float*>([buf_pred contents]);
        uint64_t* cnt_ptr = static_cast<uint64_t*>([buf_cnt contents]);
        std::memset(cnt_ptr, 0, counter_elems * sizeof(uint64_t));

        uint32_t y0 = f3.grid_h / 4;
        uint32_t y1 = y0 + std::max(1u, f3.grid_h / 2);
        uint32_t mx = std::min(st.motor_col_x, f3.grid_w - 1);

        for (uint64_t wt = 0; wt < num_world_ticks; ++wt) {
            // 1. Commit receptor external forecast + interior pred_prev BEFORE world observation
            double ep_sum[4] = {};
            uint32_t ep_cnt = 0;
            for (uint32_t y = y0; y < y1; ++y) {
                const float* a = act_ptr + (y * f3.grid_w) * 16;
                for (int c = 0; c < 4; ++c) {
                    if (std::isfinite(a[8 + c])) ep_sum[c] += static_cast<double>(a[8 + c]);
                }
                ep_cnt++;
            }
            float ext_pred[4] = {};
            for (int c = 0; c < 4; ++c) ext_pred[c] = ep_cnt > 0 ? static_cast<float>(ep_sum[c] / ep_cnt) : 0.0f;

            for (uint32_t c = 0; c < n_cells; ++c) {
                pred_ptr[c * 4 + 0] = act_ptr[c * 16 + 8];
                pred_ptr[c * 4 + 1] = act_ptr[c * 16 + 9];
                pred_ptr[c * 4 + 2] = act_ptr[c * 16 + 10];
                pred_ptr[c * 4 + 3] = act_ptr[c * 16 + 11];
            }

            // 2. Read motor patch & step isolated TouchWorld
            float prev_rec[4];
            for (int c = 0; c < 4; ++c) prev_rec[c] = st.world.last_rec[c];

            double msum = 0.0;
            uint32_t mcnt = 0;
            for (uint32_t y = y0; y < y1; ++y) {
                float mv = act_ptr[(y * f3.grid_w + mx) * 16 + 4];
                if (std::isfinite(mv)) msum += static_cast<double>(mv);
                mcnt++;
            }
            float motor = mcnt > 0 ? static_cast<float>(msum / mcnt) : 0.0f;
            float rec[4] = {};
            touch_world_step(st.world, motor, st.world_mode, rec);

            // 2b. Score actual external sensory forecast against raw transducer rec[0..3]
            wp02_score_external_prediction(st, ext_pred, rec, prev_rec);

            // 3. Additive bounded receptor injection at x=0
            for (uint32_t y = y0; y < y1; ++y) {
                float* a = act_ptr + (y * f3.grid_w) * 16;
                for (int c = 0; c < 4; ++c) {
                    float v = a[c] + rec[c];
                    a[c] = (v < -kActBound) ? -kActBound : ((v > kActBound) ? kActBound : v);
                }
            }

            // 4. Encode K_world field epochs in ONE Metal command buffer (bounded per-tick autoreleasepool)
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

                for (uint32_t k = 0; k < st.epochs_per_world_tick; ++k) {
                    uint64_t cur_ep = f3.epoch;
                    uint32_t phase = select_permuted_phase(f3.seed, cur_ep, 4);
                    uint32_t np = vn_np[phase];
                    uint32_t ntgs_pair = (np + tg_size - 1) / tg_size;

                    Wp02ParamsGPU gp{};
                    gp.n_cells = n_cells;
                    gp.grid_w = f3.grid_w;
                    gp.grid_h = f3.grid_h;
                    gp.num_pairs = np;
                    gp.epoch_lo = static_cast<uint32_t>(cur_ep & 0xFFFFFFFFULL);
                    gp.epoch_hi = static_cast<uint32_t>(cur_ep >> 32);
                    gp.phase = phase;
                    gp.law = static_cast<uint32_t>(st.law);
                    gp.seed_lo = static_cast<uint32_t>(f3.seed & 0xFFFFFFFFULL);
                    gp.seed_hi = static_cast<uint32_t>(f3.seed >> 32);
                    gp.ablation_flags = st.ablation_flags;
                    gp.r3_base_mut_u32 = st.r3_base_mut_u32;
                    for (int c = 0; c < 4; ++c) gp.ext_err_receptor[c] = st.ext_err_receptor[c];

                    if (np > 0) {
                        [enc setComputePipelineState:impl_->pso_wp02_pair];
                        [enc setBuffer:buf_act offset:0 atIndex:0];
                        [enc setBuffer:buf_ops offset:0 atIndex:1];
                        [enc setBuffer:buf_theta offset:0 atIndex:2];
                        [enc setBuffer:buf_meta offset:0 atIndex:3];
                        [enc setBuffer:buf_bank offset:0 atIndex:4];
                        [enc setBuffer:buf_m offset:0 atIndex:5];
                        [enc setBuffer:buf_vn[phase] offset:0 atIndex:6];
                        [enc setBytes:&gp length:sizeof(gp) atIndex:7];
                        [enc setBuffer:buf_cnt offset:0 atIndex:8];
                        [enc dispatchThreadgroups:MTLSizeMake(ntgs_pair, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg_size, 1, 1)];
                    }

                    [enc setComputePipelineState:impl_->pso_wp02_cell];
                    [enc setBuffer:buf_act offset:0 atIndex:0];
                    [enc setBuffer:buf_ops offset:0 atIndex:1];
                    [enc setBuffer:buf_theta offset:0 atIndex:2];
                    [enc setBuffer:buf_meta offset:0 atIndex:3];
                    [enc setBuffer:buf_h offset:0 atIndex:4];
                    [enc setBuffer:buf_m offset:0 atIndex:5];
                    [enc setBuffer:buf_pred offset:0 atIndex:6];
                    [enc setBytes:&gp length:sizeof(gp) atIndex:7];
                    [enc setBuffer:buf_cnt offset:0 atIndex:8];
                    [enc dispatchThreadgroups:MTLSizeMake(num_tgs_cell, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg_size, 1, 1)];

                    f3.telem.epochs++;
                    f3.telem.encounters += np;
                    f3.epoch++;
                }

                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if ([cb status] != MTLCommandBufferStatusCompleted) {
                    throw std::runtime_error("Metal WP-02 command buffer failed");
                }
            }
            st.wp02_telem.world_ticks++;
        }

        // Reduce 64-bit TG counters once at end of multi-tick batch
        for (uint32_t tg = 0; tg < num_tgs_cell; ++tg) {
            const uint64_t* row = cnt_ptr + static_cast<size_t>(tg) * kWp02CntStride;
            f3.telem.r_debit += row[0];
            f3.telem.r_dissip += row[1];
            f3.telem.r_inflow += row[2];
            f3.telem.r_overflow += row[3];
            f3.telem.clip_count += row[4];
            f3.telem.diffuse_ops += row[5];
            f3.telem.proj_lr_ops += row[6];
            f3.telem.safety_flags |= row[7];
            st.wp02_telem.param_updates += row[8];
            st.wp02_telem.struct_proposals += row[9];
            st.wp02_telem.plast_debit_micro += row[10];
            st.wp02_telem.local_consistency_err_micro_sum += row[11];
            st.wp02_telem.quiet_cell_samples += row[12];
            st.wp02_telem.struct_effective_edits += row[13];
            st.wp02_telem.struct_noop_edits += row[14];
            st.wp02_telem.struct_eff_near_rec += row[15];
            st.wp02_telem.struct_eff_interior += row[16];
            f3.telem.safety_flags |= row[17];
        }

        std::memcpy(f3.act.data(), [buf_act contents], f3.act.size() * sizeof(float));
        std::memcpy(f3.ops.data(), [buf_ops contents], f3.ops.size() * sizeof(uint32_t));
        std::memcpy(f3.theta.data(), [buf_theta contents], f3.theta.size() * sizeof(float));
        std::memcpy(f3.meta.data(), [buf_meta contents], f3.meta.size() * sizeof(CellMetaF3));
        std::memcpy(st.h.data(), [buf_h contents], st.h.size() * sizeof(float));
        std::memcpy(st.m.data(), [buf_m contents], st.m.size() * sizeof(float));
        std::memcpy(st.pred_prev.data(), [buf_pred contents], st.pred_prev.size() * sizeof(float));
    }
}

} // namespace c3f
