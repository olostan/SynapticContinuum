#pragma FP_CONTRACT OFF
#include <metal_stdlib>
using namespace metal;

constant uint kTapeBytes = 64;
constant uint kActDim = 16;
constant uint kF3Slots = 16;
constant uint kF3OpFloats = 144;

constant int kRMaxMicro = 4000000;
constant int kRInflowMicro = 20000;
constant int kRDissipDivisor = 200;

constant int kCostWriteBlock4 = 200000;
constant int kCostWriteSlot = 50000;
constant int kCostProjLR = 10000;
constant int kCostDiffuse = 5000;
constant int kCostMutateParam = 10000;

constant float kActBound = 4.0f;
constant float kThetaBound = 2.0f;
constant float kDiffuseCap = 0.5f;

constant uint kSafetyNonFinite = 1u << 0;
constant uint kSafetyUnderflow = 1u << 1;

constant uint kFlagBffHeads = 1u << 0;
constant uint kFlagSpatial = 1u << 1;
constant uint kFlagMutableOps = 1u << 2;
constant uint kFlagOpenBoundary = 1u << 3;
constant uint kFlagActClamp = 1u << 4;
constant uint kFlagEnableTelem = 1u << 5;

constant uint PURPOSE_F1_MUT = 3;
constant uint PURPOSE_F1_MIG = 4;
constant uint PURPOSE_F3_MUT_PARAM = 5;
constant uint PURPOSE_F3_POST_MUT = 6;

struct F1Prov {
    ulong lineage_id;
    ulong parent_id;
    uint birth_epoch;
    uint edit_count;
    ulong pad;
};

struct CellMetaF3 {
    int r_micro;
    uint flags;
    ulong lineage_id;
    ulong parent_id;
    uint birth_epoch;
    uint edit_count;
};

struct SimParamsGPU {
    uint n_cells;
    uint grid_w;
    uint grid_h;
    uint fuel;

    uint epoch_lo;
    uint epoch_hi;
    uint phase;
    uint mutation_prob_u30;

    uint seed_lo;
    uint seed_hi;
    uint seed_epoch_lo;
    uint seed_epoch_hi;

    uint variant_flags;
    uint mig_prob_u32;
    uint mut_prob_u32;
    uint num_pairs;
};

// Exact upstream cubff@f212e849 SplitMix64
inline ulong splitmix64(ulong seed) {
    ulong z = seed + 0x9e3779b97f4a7c15UL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9UL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebUL;
    return z ^ (z >> 31);
}

// Exact Philox-4x32-10
inline uint4 philox4x32_10(uint4 c, uint2 k) {
    const uint M0 = 0xD2511F53u;
    const uint M1 = 0xCD9E8D57u;
    const uint W0 = 0x9E3779B9u;
    const uint W1 = 0xBB67AE85u;

    for (int r = 0; r < 10; ++r) {
        ulong p0 = ulong(M0) * ulong(c.x);
        ulong p1 = ulong(M1) * ulong(c.z);
        uint hi0 = uint(p0 >> 32);
        uint lo0 = uint(p0);
        uint hi1 = uint(p1 >> 32);
        uint lo1 = uint(p1);

        c = uint4(hi1 ^ c.y ^ k.x, lo1, hi0 ^ c.w ^ k.y, lo0);
        k.x += W0;
        k.y += W1;
    }
    return c;
}

inline uint4 philox_domain(uint seed_lo, uint seed_hi, uint epoch_lo, uint epoch_hi,
                           uint phase, uint cell_or_pair_id, uint purpose, uint op_or_byte_idx) {
    uint4 ctr = uint4(
        epoch_lo,
        ((epoch_hi & 0xFFFFFFu) << 8) | (phase & 0xFFu),
        cell_or_pair_id,
        ((purpose & 0xFFFFu) << 16) | (op_or_byte_idx & 0xFFFFu)
    );
    return philox4x32_10(ctr, uint2(seed_lo, seed_hi));
}

inline float u32_to_signed_float(uint x) {
    return (float(x >> 8) * (1.0f / 16777216.0f)) * 2.0f - 1.0f;
}

inline float sigmoid_f32(float x) {
    return 1.0f / (1.0f + exp(-x));
}

inline float clamp_and_log(float v, float lo, float hi, thread ulong& clip_count, thread ulong& clipped_delta_micro) {
    if (v < lo) {
        clip_count++;
        clipped_delta_micro += ulong(rint((lo - v) * 1000000.0f));
        return lo;
    }
    if (v > hi) {
        clip_count++;
        clipped_delta_micro += ulong(rint((v - hi) * 1000000.0f));
        return hi;
    }
    return v;
}

// Threadgroup parallel reduction of a single ulong value (safe for any tg_size <= 256)
inline void tg_reduce_add_u64(threadgroup ulong* scratch, uint tid, uint tg_size,
                              ulong val, device ulong* out_slot) {
    scratch[tid] = val;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (tid < stride && (tid + stride) < tg_size) {
            scratch[tid] += scratch[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        *out_slot += scratch[0];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

inline void tg_reduce_or_u64(threadgroup ulong* scratch, uint tid, uint tg_size,
                             ulong val, device ulong* out_slot) {
    scratch[tid] = val;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (tid < stride && (tid + stride) < tg_size) {
            scratch[tid] |= scratch[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        *out_slot |= scratch[0];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// ============================================================================
// F1 BFF Pair Kernel (Exact Upstream cubff + Spatial Derivative)
// ============================================================================

kernel void f1_bff_pair_kernel(
    device uint* tapes_u32           [[buffer(0)]],
    device F1Prov* prov              [[buffer(1)]],
    device const uint* pair_idx      [[buffer(2)]],
    constant SimParamsGPU& params    [[buffer(3)]],
    device ulong* tg_counters        [[buffer(4)]],
    uint gid                         [[thread_position_in_grid]],
    uint tid                         [[thread_position_in_threadgroup]],
    uint tg_id                       [[threadgroup_position_in_grid]],
    uint tg_size                     [[threads_per_threadgroup]]
) {
    threadgroup ulong scratch[256];

    ulong l_ops = 0;
    ulong l_steps = 0;
    ulong l_bscan = 0;
    ulong l_fexh = 0;
    ulong l_edits = 0;
    ulong l_changed = 0;
    ulong l_muts = 0;

    if (gid < params.num_pairs) {
        uint p1 = pair_idx[2u * gid];
        uint p2 = pair_idx[2u * gid + 1u];

        uchar tape[128];
        uchar orig[128];

        // Explicit safe shift/mask unpack (zero pointer-aliasing UB)
        uint base1 = p1 * 16u;
        uint base2 = p2 * 16u;
        for (uint w = 0; w < 16u; ++w) {
            uint v1 = tapes_u32[base1 + w];
            tape[4u * w + 0u] = uchar(v1 & 0xFFu);
            tape[4u * w + 1u] = uchar((v1 >> 8) & 0xFFu);
            tape[4u * w + 2u] = uchar((v1 >> 16) & 0xFFu);
            tape[4u * w + 3u] = uchar((v1 >> 24) & 0xFFu);

            uint v2 = tapes_u32[base2 + w];
            tape[64u + 4u * w + 0u] = uchar(v2 & 0xFFu);
            tape[64u + 4u * w + 1u] = uchar((v2 >> 8) & 0xFFu);
            tape[64u + 4u * w + 2u] = uchar((v2 >> 16) & 0xFFu);
            tape[64u + 4u * w + 3u] = uchar((v2 >> 24) & 0xFFu);
        }
        // Pre-execution mutation
        bool is_spatial = (params.variant_flags & kFlagSpatial) != 0;
        if (!is_spatial) {
            if (params.mutation_prob_u30 > 0u) {
                ulong seed_ep = (ulong(params.seed_epoch_hi) << 32) | ulong(params.seed_epoch_lo);
                ulong base_rng = (ulong(params.n_cells) * seed_ep + ulong(gid)) * 128UL;
                for (uint i = 0; i < 128u; ++i) {
                    ulong r = splitmix64(base_rng + ulong(i));
                    uchar repl = uchar(r & 0xFFUL);
                    ulong prob_rng = (r >> 8) & ((1UL << 30) - 1UL);
                    if (prob_rng < ulong(params.mutation_prob_u30)) {
                        tape[i] = repl;
                        l_muts++;
                    }
                }
            }
        } else {
            if (params.mut_prob_u32 > 0u) {
                for (uint i = 0; i < 128u; ++i) {
                    uint cid = (i < 64u) ? p1 : p2;
                    uint byte_i = i & 63u;
                    uint4 o = philox_domain(params.seed_lo, params.seed_hi,
                                            params.epoch_lo, params.epoch_hi,
                                            params.phase, cid, PURPOSE_F1_MUT, byte_i);
                    if (o.x < params.mut_prob_u32) {
                        tape[i] = uchar(o.y & 0xFFu);
                        l_muts++;
                    }
                }
            }
        }
        // Snapshot post-mutation tape so effective_edits & parent_id reflect execution, not exogenous mutation
        for (uint i = 0; i < 128u; ++i) orig[i] = tape[i];

        // Canonical BFF execution
        int pos = 0;
        int head0 = 0;
        int head1 = 0;
        if ((params.variant_flags & kFlagBffHeads) != 0) {
            head0 = int(tape[0] & 127u);
            head1 = int(tape[1] & 127u);
            pos = 2;
        } else {
            head0 = 128;
            head1 = 128;
            pos = 0;
        }

        uint nskip = 0;
        uint step = 0;
        uint fuel = params.fuel;
        for (; step < fuel; ++step) {
            head0 &= 127;
            head1 &= 127;
            uchar cmd = tape[pos];
            bool is_op = true;
            switch (cmd) {
                case '<': head0--; break;
                case '>': head0++; break;
                case '{': head1--; break;
                case '}': head1++; break;
                case '+': tape[head0]++; break;
                case '-': tape[head0]--; break;
                case '.': tape[head1] = tape[head0]; break;
                case ',': tape[head0] = tape[head1]; break;
                case '[':
                    if (tape[head0] == 0) {
                        int scanclosed = 1;
                        pos++;
                        for (; pos < 128 && scanclosed > 0; ++pos) {
                            l_bscan++;
                            if (tape[pos] == ']') scanclosed--;
                            if (tape[pos] == '[') scanclosed++;
                        }
                        pos--;
                        if (scanclosed != 0) {
                            pos = 128;
                        }
                    }
                    break;
                case ']':
                    if (tape[head0] != 0) {
                        int scanopen = 1;
                        pos--;
                        for (; pos >= 0 && scanopen > 0; --pos) {
                            l_bscan++;
                            if (tape[pos] == ']') scanopen++;
                            if (tape[pos] == '[') scanopen--;
                        }
                        pos++;
                        if (scanopen != 0) {
                            pos = -1;
                        }
                    }
                    break;
                default:
                    is_op = false;
                    break;
            }
            if (!is_op) nskip++;
            if (pos < 0) {
                step++;
                break;
            }
            pos++;
            if (pos >= 128) {
                step++;
                break;
            }
        }

        l_steps = ulong(step);
        l_ops = ulong(step - nskip);
        if (step == fuel && pos >= 0 && pos < 128) l_fexh = 1UL;

        uint diff0 = 0;
        uint diff1 = 0;
        for (uint i = 0; i < 64u; ++i) {
            if (tape[i] != orig[i]) diff0++;
            if (tape[64u + i] != orig[64u + i]) diff1++;
        }
        l_edits = ulong(diff0 + diff1);
        if (diff0 > 0u) {
            l_changed++;
            prov[p1].edit_count += diff0;
            prov[p1].parent_id = prov[p2].lineage_id;
        }
        if (diff1 > 0u) {
            l_changed++;
            prov[p2].edit_count += diff1;
            prov[p2].parent_id = prov[p1].lineage_id;
        }

        // Explicit safe shift/mask pack
        for (uint w = 0; w < 16u; ++w) {
            tapes_u32[base1 + w] = uint(tape[4u * w + 0u])
                                 | (uint(tape[4u * w + 1u]) << 8)
                                 | (uint(tape[4u * w + 2u]) << 16)
                                 | (uint(tape[4u * w + 3u]) << 24);
            tapes_u32[base2 + w] = uint(tape[64u + 4u * w + 0u])
                                 | (uint(tape[64u + 4u * w + 1u]) << 8)
                                 | (uint(tape[64u + 4u * w + 2u]) << 16)
                                 | (uint(tape[64u + 4u * w + 3u]) << 24);
        }
    }

    if ((params.variant_flags & kFlagEnableTelem) != 0) {
        uint cbase = tg_id * 8u;
        tg_reduce_add_u64(scratch, tid, tg_size, l_ops,     &tg_counters[cbase + 0u]);
        tg_reduce_add_u64(scratch, tid, tg_size, l_steps,   &tg_counters[cbase + 1u]);
        tg_reduce_add_u64(scratch, tid, tg_size, l_bscan,   &tg_counters[cbase + 2u]);
        tg_reduce_add_u64(scratch, tid, tg_size, l_fexh,    &tg_counters[cbase + 3u]);
        tg_reduce_add_u64(scratch, tid, tg_size, l_edits,   &tg_counters[cbase + 4u]);
        tg_reduce_add_u64(scratch, tid, tg_size, l_changed, &tg_counters[cbase + 5u]);
        tg_reduce_add_u64(scratch, tid, tg_size, l_muts,    &tg_counters[cbase + 6u]);
    }
}

kernel void f1_spatial_migrate_kernel(
    device uint* tapes_u32           [[buffer(0)]],
    device F1Prov* prov              [[buffer(1)]],
    device const uint* mig_pairs     [[buffer(2)]],
    constant SimParamsGPU& params    [[buffer(3)]],
    device ulong* tg_counters        [[buffer(4)]],
    uint gid                         [[thread_position_in_grid]],
    uint tid                         [[thread_position_in_threadgroup]],
    uint tg_id                       [[threadgroup_position_in_grid]],
    uint tg_size                     [[threads_per_threadgroup]]
) {
    threadgroup ulong scratch[256];
    ulong l_migs = 0;

    if (gid < params.num_pairs && params.mig_prob_u32 > 0u) {
        uint4 o = philox_domain(params.seed_lo, params.seed_hi,
                                params.epoch_lo, params.epoch_hi,
                                params.phase, gid, PURPOSE_F1_MIG, 0u);
        if (o.x < params.mig_prob_u32) {
            uint c0 = mig_pairs[2u * gid];
            uint c1 = mig_pairs[2u * gid + 1u];
            uint b0 = c0 * 16u;
            uint b1 = c1 * 16u;
            for (uint w = 0; w < 16u; ++w) {
                uint tmp = tapes_u32[b0 + w];
                tapes_u32[b0 + w] = tapes_u32[b1 + w];
                tapes_u32[b1 + w] = tmp;
            }
            F1Prov tp = prov[c0];
            prov[c0] = prov[c1];
            prov[c1] = tp;
            l_migs = 1UL;
        }
    }

    if ((params.variant_flags & kFlagEnableTelem) != 0) {
        tg_reduce_add_u64(scratch, tid, tg_size, l_migs, &tg_counters[tg_id * 8u + 7u]);
    }
}

// ============================================================================
// F3 Operator Chemistry Pair Kernel & Post-Commit Mutation Kernel
// ============================================================================

kernel void f3_pair_phase_kernel(
    device float* act                [[buffer(0)]],
    device uint* ops                 [[buffer(1)]],
    device float* theta              [[buffer(2)]],
    device CellMetaF3* meta          [[buffer(3)]],
    device const float* bank_fp32    [[buffer(4)]],
    device const uint* pair_idx      [[buffer(5)]],
    constant SimParamsGPU& params    [[buffer(6)]],
    device ulong* tg_counters        [[buffer(7)]],
    uint gid                         [[thread_position_in_grid]],
    uint tid                         [[thread_position_in_threadgroup]],
    uint tg_id                       [[threadgroup_position_in_grid]],
    uint tg_size                     [[threads_per_threadgroup]]
) {
    threadgroup ulong scratch[256];

    ulong l_debit = 0;
    ulong l_dissip = 0;
    ulong l_inflow = 0;
    ulong l_overflow = 0;
    ulong l_clip = 0;
    ulong l_w_att = 0;
    ulong l_w_com = 0;
    ulong l_mut_p = 0;
    ulong l_diff = 0;
    ulong l_proj = 0;
    ulong l_safety = 0;
    ulong l_cdelta = 0;
    ulong l_eff_edits = 0;
    ulong l_dest_w = 0;
    ulong l_cons_w = 0;

    bool mutable_ops = (params.variant_flags & kFlagMutableOps) != 0;
    bool act_clamp = (params.variant_flags & kFlagActClamp) != 0;

    if (gid < params.num_pairs) {
        uint c_id[2] = {pair_idx[2u * gid], pair_idx[2u * gid + 1u]};

        float a_pre[2][16];
        float a_work[2][16];
        uint P_pre[2][16];
        uint P_work[2][16];
        float th_pre[2][16];
        float th_work[2][16];
        int r_rem[2];
        float W[2][16];

        bool has_write[2][16];
        uint write_P[2][16];
        float write_th[2][16];

        for (int s = 0; s < 2; ++s) {
            uint cid = c_id[s];
            uint base = cid * 16u;
            for (int c = 0; c < 16; ++c) {
                a_pre[s][c] = act[base + uint(c)];
                a_work[s][c] = a_pre[s][c];
                P_pre[s][c] = ops[base + uint(c)];
                P_work[s][c] = P_pre[s][c];
                th_pre[s][c] = theta[base + uint(c)];
                th_work[s][c] = th_pre[s][c];
                W[s][c] = 0.0f;
                has_write[s][c] = false;
                write_P[s][c] = 0u;
                write_th[s][c] = 0.0f;
            }
            r_rem[s] = meta[cid].r_micro;
        }

        // Sequential slot evaluation k = 0..15 independently for each participant
        for (int s = 0; s < 2; ++s) {
            uint cid = c_id[s];
            for (uint k = 0; k < kF3Slots; ++k) {
                uint w = P_pre[s][k];
                uint op = w & 0x7u;
                if (!mutable_ops && (op == 6u || op == 7u)) op = 0u;
                uint src = (w >> 3) & 0xFu;
                uint dst = (w >> 7) & 0xFu;
                uint param_idx = (w >> 11) & 0xFFu;
                uint gain_q = (w >> 19) & 0xFFu;
                uint gate_ch = (w >> 27) & 0xFu;
                uint mode_flag = (w >> 31) & 0x1u;

                float alpha_s = (float(gain_q) - 128.0f) * (1.0f / 128.0f);
                float alpha_pos = float(gain_q) * (1.0f / 255.0f);

                if (op == 1u) {
                    // MIX (immediate [-4,4] clamp after isfinite check)
                    float val = a_work[s][dst]
                              + 0.5f * alpha_s * (a_work[s][src] - a_work[s][dst])
                              + 0.1f * th_work[s][dst];
                    if (!isfinite(val)) {
                        l_safety |= kSafetyNonFinite;
                        val = 0.0f;
                    }
                    a_work[s][dst] = clamp_and_log(val, -kActBound, kActBound, l_clip, l_cdelta);
                } else if (op == 2u) {
                    // GATE
                    float g = sigmoid_f32(2.0f * alpha_s * a_work[s][src]);
                    float val = a_work[s][dst] * g;
                    if (!isfinite(val)) {
                        l_safety |= kSafetyNonFinite;
                        val = 0.0f;
                    }
                    a_work[s][dst] = val;
                } else if (op == 3u) {
                    // PROJ_LR
                    if (r_rem[s] >= kCostProjLR) {
                        r_rem[s] -= kCostProjLR;
                        l_debit += ulong(kCostProjLR);
                        l_proj++;

                        uint bbase = (param_idx & 7u) * kF3OpFloats;
                        float proj[4];
                        for (int r = 0; r < 4; ++r) {
                            float acc = 0.0f;
                            for (int i = 0; i < 16; ++i) {
                                acc += bank_fp32[bbase + 64u + uint(i * 4 + r)] * a_work[s][i];
                            }
                            if (!isfinite(acc)) {
                                l_safety |= kSafetyNonFinite;
                                acc = 0.0f;
                            }
                            proj[r] = acc;
                        }
                        float next_a[16];
                        for (int i = 0; i < 16; ++i) {
                            float uv = 0.0f;
                            for (int r = 0; r < 4; ++r) {
                                uv += bank_fp32[bbase + uint(i * 4 + r)] * proj[r];
                            }
                            float val = a_work[s][i] + uv + bank_fp32[bbase + 128u + uint(i)];
                            if (!isfinite(val)) {
                                l_safety |= kSafetyNonFinite;
                                val = 0.0f;
                            }
                            next_a[i] = clamp_and_log(val, -kActBound, kActBound, l_clip, l_cdelta);
                        }
                        for (int i = 0; i < 16; ++i) a_work[s][i] = next_a[i];
                    }
                } else if (op == 4u) {
                    // DIFFUSE_NBR
                    if (r_rem[s] >= kCostDiffuse) {
                        r_rem[s] -= kCostDiffuse;
                        l_debit += ulong(kCostDiffuse);
                        l_diff++;
                        W[s][src] += 0.25f * alpha_pos;
                        if (!isfinite(W[s][src])) {
                            l_safety |= kSafetyNonFinite;
                            W[s][src] = 0.0f;
                        }
                    }
                } else if (op == 5u) {
                    // SUPPRESS
                    float sup = 1.0f - 0.5f * sigmoid_f32(2.0f * alpha_s * a_work[s][src]);
                    float val = a_work[s][dst] * sup;
                    if (!isfinite(val)) {
                        l_safety |= kSafetyNonFinite;
                        val = 0.0f;
                    }
                    a_work[s][dst] = val;
                } else if (op == 6u) {
                    // WRITE_BLOCK4 / WRITE_SLOT (gate-first!)
                    if (a_work[s][gate_ch] > 0.0f) {
                        l_w_att++;
                        if (mode_flag == 0u) {
                            if (r_rem[s] >= kCostWriteBlock4) {
                                r_rem[s] -= kCostWriteBlock4;
                                l_debit += ulong(kCostWriteBlock4);
                                l_w_com++;
                                uint base_slot = ((dst >> 2) & 3u) * 4u;
                                for (uint m = 0; m < 4u; ++m) {
                                    uint sl = base_slot + m;
                                    has_write[s][sl] = true;
                                    write_P[s][sl] = P_pre[s][sl];
                                    write_th[s][sl] = th_pre[s][sl];
                                }
                            }
                        } else {
                            if (r_rem[s] >= kCostWriteSlot) {
                                r_rem[s] -= kCostWriteSlot;
                                l_debit += ulong(kCostWriteSlot);
                                l_w_com++;
                                has_write[s][dst] = true;
                                write_P[s][dst] = P_pre[s][src];
                                write_th[s][dst] = th_pre[s][src];
                            }
                        }
                    }
                } else if (op == 7u) {
                    // MUTATE_PARAM
                    if (r_rem[s] >= kCostMutateParam) {
                        r_rem[s] -= kCostMutateParam;
                        l_debit += ulong(kCostMutateParam);
                        l_mut_p++;
                        uint4 o = philox_domain(params.seed_lo, params.seed_hi,
                                                params.epoch_lo, params.epoch_hi,
                                                params.phase, cid, PURPOSE_F3_MUT_PARAM, k);
                        float eta = u32_to_signed_float(o.x);
                        float val = th_work[s][dst] + 0.1f * eta;
                        if (!isfinite(val)) {
                            l_safety |= kSafetyNonFinite;
                            val = 0.0f;
                        }
                        val = clamp(val, -kThetaBound, kThetaBound);
                        th_work[s][dst] = val;
                    }
                }
                if (r_rem[s] < 0) l_safety |= kSafetyUnderflow;
            }
        }

        // Pair-reduced bounded transport commit (ONE antisymmetric flux per channel)
        for (int c = 0; c < 16; ++c) {
            float w_pair = W[0][c] + W[1][c];
            float w_eff = (w_pair > kDiffuseCap) ? kDiffuseCap : w_pair;
            float delta = w_eff * (a_pre[1][c] - a_pre[0][c]);
            float v0 = a_work[0][c] + delta;
            float v1 = a_work[1][c] - delta;
            if (!isfinite(v0) || !isfinite(v1)) {
                l_safety |= kSafetyNonFinite;
                if (!isfinite(v0)) v0 = 0.0f;
                if (!isfinite(v1)) v1 = 0.0f;
            }
            a_work[0][c] = clamp_and_log(v0, -kActBound, kActBound, l_clip, l_cdelta);
            a_work[1][c] = clamp_and_log(v1, -kActBound, kActBound, l_clip, l_cdelta);
            if (act_clamp) {
                a_work[0][c] = 0.0f;
                a_work[1][c] = 0.0f;
            }
        }

        // Code/Param & Exact Integer Resource Commit
        for (int s = 0; s < 2; ++s) {
            int partner = 1 - s;
            uint cid = c_id[s];
            uint edits = 0;
            for (uint sl = 0; sl < kF3Slots; ++sl) {
                if (has_write[partner][sl]) {
                    uint old_op = P_work[s][sl] & 0x7u;
                    uint new_op = write_P[partner][sl] & 0x7u;
                    if (P_work[s][sl] != write_P[partner][sl] || th_work[s][sl] != write_th[partner][sl]) {
                        edits++;
                        l_eff_edits++;
                        if (old_op != 0u && new_op == 0u) l_dest_w++;
                        if (old_op == 0u && new_op != 0u) l_cons_w++;
                    }
                    P_work[s][sl] = write_P[partner][sl];
                    th_work[s][sl] = write_th[partner][sl];
                }
            }
            if (edits > 0u) {
                meta[cid].edit_count += edits;
                meta[cid].parent_id = meta[c_id[partner]].lineage_id;
            }

            int dissip = r_rem[s] / kRDissipDivisor;
            int cand = r_rem[s] - dissip + kRInflowMicro;
            int overflow = (cand > kRMaxMicro) ? (cand - kRMaxMicro) : 0;
            int r_new = (cand > kRMaxMicro) ? kRMaxMicro : cand;
            if (r_new < 0) l_safety |= kSafetyUnderflow;

            l_dissip += ulong(dissip);
            l_inflow += ulong(kRInflowMicro);
            l_overflow += ulong(overflow);

            meta[cid].r_micro = r_new;
            uint base = cid * 16u;
            for (int c = 0; c < 16; ++c) {
                act[base + uint(c)] = a_work[s][c];
                ops[base + uint(c)] = P_work[s][c];
                theta[base + uint(c)] = th_work[s][c];
            }
        }
    }

    // Always-on resource conservation & safety reductions!
    uint cbase = tg_id * 16u;
    tg_reduce_add_u64(scratch, tid, tg_size, l_debit,    &tg_counters[cbase + 0u]);
    tg_reduce_add_u64(scratch, tid, tg_size, l_dissip,   &tg_counters[cbase + 1u]);
    tg_reduce_add_u64(scratch, tid, tg_size, l_inflow,   &tg_counters[cbase + 2u]);
    tg_reduce_add_u64(scratch, tid, tg_size, l_overflow, &tg_counters[cbase + 3u]);
    tg_reduce_or_u64 (scratch, tid, tg_size, l_safety,   &tg_counters[cbase + 11u]);

    if ((params.variant_flags & kFlagEnableTelem) != 0) {
        tg_reduce_add_u64(scratch, tid, tg_size, l_clip,   &tg_counters[cbase + 4u]);
        tg_reduce_add_u64(scratch, tid, tg_size, l_w_att,  &tg_counters[cbase + 5u]);
        tg_reduce_add_u64(scratch, tid, tg_size, l_w_com,  &tg_counters[cbase + 6u]);
        tg_reduce_add_u64(scratch, tid, tg_size, l_mut_p,  &tg_counters[cbase + 7u]);
        tg_reduce_add_u64(scratch, tid, tg_size, l_diff,   &tg_counters[cbase + 8u]);
        tg_reduce_add_u64(scratch, tid, tg_size, l_proj,      &tg_counters[cbase + 9u]);
        tg_reduce_add_u64(scratch, tid, tg_size, l_cdelta,    &tg_counters[cbase + 12u]);
        tg_reduce_add_u64(scratch, tid, tg_size, l_eff_edits, &tg_counters[cbase + 13u]);
        tg_reduce_add_u64(scratch, tid, tg_size, l_dest_w,    &tg_counters[cbase + 14u]);
        tg_reduce_add_u64(scratch, tid, tg_size, l_cons_w,    &tg_counters[cbase + 15u]);
    }
}

kernel void f3_post_mutate_kernel(
    device uint* ops                 [[buffer(0)]],
    device float* theta              [[buffer(1)]],
    constant SimParamsGPU& params    [[buffer(2)]],
    device ulong* tg_counters        [[buffer(3)]],
    uint gid                         [[thread_position_in_grid]],
    uint tid                         [[thread_position_in_threadgroup]],
    uint tg_id                       [[threadgroup_position_in_grid]],
    uint tg_size                     [[threads_per_threadgroup]]
) {
    threadgroup ulong scratch[256];
    ulong l_post_muts = 0;

    if (gid < params.n_cells && (params.variant_flags & kFlagMutableOps) != 0 && params.mut_prob_u32 > 0u) {
        uint base = gid * 16u;
        for (uint k = 0; k < kF3Slots; ++k) {
            uint4 o = philox_domain(params.seed_lo, params.seed_hi,
                                    params.epoch_lo, params.epoch_hi,
                                    params.phase, gid, PURPOSE_F3_POST_MUT, k);
            if (o.x < params.mut_prob_u32) {
                l_post_muts++;
                if ((o.y & 1u) != 0u) {
                    uint field = o.z % 7u;
                    uint w = ops[base + k];
                    uint draw = o.w;
                    if (field == 0u)      w = (w & ~0x7u) | (draw & 0x7u);
                    else if (field == 1u) w = (w & ~(0xFu << 3)) | ((draw & 0xFu) << 3);
                    else if (field == 2u) w = (w & ~(0xFu << 7)) | ((draw & 0xFu) << 7);
                    else if (field == 3u) w = (w & ~(0xFFu << 11)) | ((draw & 0xFFu) << 11);
                    else if (field == 4u) w = (w & ~(0xFFu << 19)) | ((draw & 0xFFu) << 19);
                    else if (field == 5u) w = (w & ~(0xFu << 27)) | ((draw & 0xFu) << 27);
                    else                  w = (w & ~(0x1u << 31)) | ((draw & 0x1u) << 31);
                    ops[base + k] = w;
                } else {
                    float d = u32_to_signed_float(o.z) * 0.25f;
                    theta[base + k] = clamp(theta[base + k] + d, -kThetaBound, kThetaBound);
                }
            }
        }
    }

    if ((params.variant_flags & kFlagEnableTelem) != 0) {
        tg_reduce_add_u64(scratch, tid, tg_size, l_post_muts, &tg_counters[tg_id * 16u + 10u]);
    }
}

// ============================================================================
// WP-02 Activity-Dependent Computational Field Kernels (R1 / R2 / R3 / R3_YOKED)
// Leaves WP-01 F1 and F3 (R0) kernels 100% untouched.
// ============================================================================

struct Wp02ParamsGPU {
    uint n_cells;
    uint grid_w;
    uint grid_h;
    uint num_pairs;

    uint epoch_lo;
    uint epoch_hi;
    uint phase;
    uint law;            // 1=R1, 2=R2, 3=R3, 4=R3_YOKED

    uint seed_lo;
    uint seed_hi;
    uint ablation_flags; // bit0=clampM, bit1=severAtoM, bit2=severMtoA, bit3=freezePlast
    uint r3_base_mut_u32;

    float ext_err_receptor[4]; // receptor-local external sensory prediction error (x=0 patch only)
};

constant int kCostWp02Plast = 500;
constant uint kWp02CntStride = 20u;

inline float sanitize_f32_gpu(float v, thread ulong& l_safety) {
    if (!isfinite(v)) {
        l_safety |= kSafetyNonFinite;
        return 0.0f;
    }
    return v;
}

kernel void wp02_pair_phase_kernel(
    device float* act                [[buffer(0)]],
    device const uint* ops           [[buffer(1)]],
    device const float* theta        [[buffer(2)]],
    device CellMetaF3* meta          [[buffer(3)]],
    device const float* bank_fp32    [[buffer(4)]],
    device const float* mod_m        [[buffer(5)]],
    device const uint* pair_idx      [[buffer(6)]],
    constant Wp02ParamsGPU& params   [[buffer(7)]],
    device ulong* tg_counters        [[buffer(8)]],
    uint gid                         [[thread_position_in_grid]],
    uint tid                         [[thread_position_in_threadgroup]],
    uint tg_id                       [[threadgroup_position_in_grid]],
    uint tg_size                     [[threads_per_threadgroup]]
) {
    threadgroup ulong scratch[256];
    ulong l_debit = 0, l_dissip = 0, l_inflow = 0, l_overflow = 0;
    ulong l_clip = 0, l_diff = 0, l_proj = 0, l_safety = 0;

    bool use_m_to_a = ((params.ablation_flags & 1u) == 0u && (params.ablation_flags & 4u) == 0u);

    if (gid < params.num_pairs) {
        uint c_id[2] = {pair_idx[2u * gid], pair_idx[2u * gid + 1u]};
        float a_pre[2][16], a_work[2][16];
        uint P_pre[2][16];
        float th_pre[2][16];
        int r_rem[2];
        float W[2][16];

        for (int s = 0; s < 2; ++s) {
            uint cid = c_id[s];
            uint base = cid * 16u;
            for (int c = 0; c < 16; ++c) {
                a_pre[s][c] = sanitize_f32_gpu(act[base + uint(c)], l_safety);
                a_work[s][c] = a_pre[s][c];
                P_pre[s][c] = ops[base + uint(c)];
                th_pre[s][c] = sanitize_f32_gpu(theta[base + uint(c)], l_safety);
                W[s][c] = 0.0f;
            }
            r_rem[s] = meta[cid].r_micro;
        }

        for (int s = 0; s < 2; ++s) {
            uint cid = c_id[s];
            float m0 = use_m_to_a ? sanitize_f32_gpu(mod_m[cid * 4u + 0u], l_safety) : 0.0f;
            float proj_scale = 0.5f + 0.5f * sigmoid_f32(2.0f * m0);

            for (uint k = 0; k < kF3Slots; ++k) {
                uint w = P_pre[s][k];
                uint op = w & 0x7u;
                if (op == 6u || op == 7u) op = 0u;
                uint src = (w >> 3) & 0xFu;
                uint dst = (w >> 7) & 0xFu;
                uint param_idx = (w >> 11) & 0xFFu;
                uint gain_q = (w >> 19) & 0xFFu;
                float alpha_s = (float(gain_q) - 128.0f) * (1.0f / 128.0f);
                float alpha_pos = float(gain_q) * (1.0f / 255.0f);

                if (op == 1u) {
                    float val = sanitize_f32_gpu(a_work[s][dst] + 0.5f * alpha_s * (a_work[s][src] - a_work[s][dst]) + 0.1f * th_pre[s][dst], l_safety);
                    if (val < -kActBound) { l_clip++; val = -kActBound; }
                    else if (val > kActBound) { l_clip++; val = kActBound; }
                    a_work[s][dst] = val;
                } else if (op == 2u) {
                    float val = sanitize_f32_gpu(a_work[s][dst] * sigmoid_f32(2.0f * alpha_s * a_work[s][src]), l_safety);
                    a_work[s][dst] = val;
                } else if (op == 3u) {
                    if (r_rem[s] >= kCostProjLR) {
                        r_rem[s] -= kCostProjLR;
                        l_debit += ulong(kCostProjLR);
                        l_proj++;
                        uint bbase = (param_idx & 7u) * kF3OpFloats;
                        float proj[4];
                        for (int r = 0; r < 4; ++r) {
                            float acc = 0.0f;
                            for (int i = 0; i < 16; ++i) acc += bank_fp32[bbase + 64u + uint(i * 4 + r)] * a_work[s][i];
                            proj[r] = sanitize_f32_gpu(acc, l_safety);
                        }
                        float next_a[16];
                        for (int i = 0; i < 16; ++i) {
                            float uv = 0.0f;
                            for (int r = 0; r < 4; ++r) uv += bank_fp32[bbase + uint(i * 4 + r)] * proj[r];
                            float val = sanitize_f32_gpu(a_work[s][i] + proj_scale * (uv + bank_fp32[bbase + 128u + uint(i)]), l_safety);
                            if (val < -kActBound) { l_clip++; val = -kActBound; }
                            else if (val > kActBound) { l_clip++; val = kActBound; }
                            next_a[i] = val;
                        }
                        for (int i = 0; i < 16; ++i) a_work[s][i] = next_a[i];
                    }
                } else if (op == 4u) {
                    if (r_rem[s] >= kCostDiffuse) {
                        r_rem[s] -= kCostDiffuse;
                        l_debit += ulong(kCostDiffuse);
                        l_diff++;
                        W[s][src] += 0.25f * alpha_pos;
                    }
                } else if (op == 5u) {
                    float val = sanitize_f32_gpu(a_work[s][dst] * (1.0f - 0.5f * sigmoid_f32(2.0f * alpha_s * a_work[s][src])), l_safety);
                    a_work[s][dst] = val;
                }
            }
        }

        for (int c = 0; c < 16; ++c) {
            float w_pair = W[0][c] + W[1][c];
            float w_eff = (w_pair > kDiffuseCap) ? kDiffuseCap : w_pair;
            float delta = w_eff * (a_pre[1][c] - a_pre[0][c]);
            float v0 = sanitize_f32_gpu(a_work[0][c] + delta, l_safety);
            float v1 = sanitize_f32_gpu(a_work[1][c] - delta, l_safety);
            a_work[0][c] = clamp(v0, -kActBound, kActBound);
            a_work[1][c] = clamp(v1, -kActBound, kActBound);
        }

        for (int s = 0; s < 2; ++s) {
            uint cid = c_id[s];
            int dissip = r_rem[s] / kRDissipDivisor;
            int cand = r_rem[s] - dissip + kRInflowMicro;
            int overflow = (cand > kRMaxMicro) ? (cand - kRMaxMicro) : 0;
            int r_new = (cand > kRMaxMicro) ? kRMaxMicro : cand;
            if (r_new < 0) l_safety |= kSafetyUnderflow;
            l_dissip += ulong(dissip);
            l_inflow += ulong(kRInflowMicro);
            l_overflow += ulong(overflow);
            meta[cid].r_micro = r_new;
            uint base = cid * 16u;
            for (int c = 0; c < 16; ++c) act[base + uint(c)] = a_work[s][c];
        }
    }

    uint cbase = tg_id * kWp02CntStride;
    tg_reduce_add_u64(scratch, tid, tg_size, l_debit,    &tg_counters[cbase + 0u]);
    tg_reduce_add_u64(scratch, tid, tg_size, l_dissip,   &tg_counters[cbase + 1u]);
    tg_reduce_add_u64(scratch, tid, tg_size, l_inflow,   &tg_counters[cbase + 2u]);
    tg_reduce_add_u64(scratch, tid, tg_size, l_overflow, &tg_counters[cbase + 3u]);
    tg_reduce_add_u64(scratch, tid, tg_size, l_clip,     &tg_counters[cbase + 4u]);
    tg_reduce_add_u64(scratch, tid, tg_size, l_diff,     &tg_counters[cbase + 5u]);
    tg_reduce_add_u64(scratch, tid, tg_size, l_proj,     &tg_counters[cbase + 6u]);
    tg_reduce_or_u64 (scratch, tid, tg_size, l_safety,   &tg_counters[cbase + 7u]);
}

kernel void wp02_cell_step_kernel(
    device float* act                [[buffer(0)]],
    device uint* ops                 [[buffer(1)]],
    device float* theta              [[buffer(2)]],
    device CellMetaF3* meta          [[buffer(3)]],
    device float* trace_h            [[buffer(4)]],
    device float* mod_m              [[buffer(5)]],
    device const float* pred_prev    [[buffer(6)]],
    constant Wp02ParamsGPU& params   [[buffer(7)]],
    device ulong* tg_counters        [[buffer(8)]],
    uint gid                         [[thread_position_in_grid]],
    uint tid                         [[thread_position_in_threadgroup]],
    uint tg_id                       [[threadgroup_position_in_grid]],
    uint tg_size                     [[threads_per_threadgroup]]
) {
    threadgroup ulong scratch[256];
    ulong l_p_upd = 0, l_s_prop = 0, l_p_deb = 0, l_perr = 0, l_quiet = 0;
    ulong l_s_eff = 0, l_s_noop = 0, l_s_near = 0, l_s_int = 0, l_safety = 0;

    bool clamp_m = (params.ablation_flags & 1u) != 0u;
    bool sever_a_to_m = (params.ablation_flags & 2u) != 0u;
    bool use_m_to_a = (!clamp_m && (params.ablation_flags & 4u) == 0u);
    bool freeze_plast = (params.ablation_flags & 8u) != 0u;

    uint rec_y0 = params.grid_h / 4u;
    uint rec_y1 = rec_y0 + max(1u, params.grid_h / 2u);

    if (gid < params.n_cells) {
        uint base16 = gid * 16u;
        uint base4 = gid * 4u;
        uint x = gid % params.grid_w;
        uint y = gid / params.grid_w;
        bool is_receptor = (x == 0u && y >= rec_y0 && y < rec_y1);

        float m0 = sanitize_f32_gpu(mod_m[base4 + 0u], l_safety);
        float m1 = sanitize_f32_gpu(mod_m[base4 + 1u], l_safety);
        float m2 = sanitize_f32_gpu(mod_m[base4 + 2u], l_safety);
        float m3 = sanitize_f32_gpu(mod_m[base4 + 3u], l_safety);

        float leak = 0.05f * sigmoid_f32(2.0f * (use_m_to_a ? m2 : 0.0f));
        float a_loc[16];
        float a_abs_sum = 0.0f;
        for (int c = 0; c < 16; ++c) {
            float a_in = sanitize_f32_gpu(act[base16 + uint(c)], l_safety);
            float v = sanitize_f32_gpu(a_in * (1.0f - leak), l_safety);
            a_loc[c] = v;
            act[base16 + uint(c)] = v;
            a_abs_sum += fabs(v);
        }
        if (a_abs_sum < 0.05f) l_quiet = 1UL;

        // Multi-timescale eligibility traces matching CPU wp02_field.cpp exactly
        float h_loc[16];
        for (int c = 0; c < 4; ++c) {
            float h0 = sanitize_f32_gpu(trace_h[base16 + uint(c)], l_safety);
            float h4 = sanitize_f32_gpu(trace_h[base16 + uint(4 + c)], l_safety);
            float h8 = sanitize_f32_gpu(trace_h[base16 + uint(8 + c)], l_safety);
            float h12 = sanitize_f32_gpu(trace_h[base16 + uint(12 + c)], l_safety);
            h_loc[c]      = sanitize_f32_gpu(0.50f * h0 + 0.50f * a_loc[c], l_safety);
            h_loc[4 + c]  = sanitize_f32_gpu(0.99f * h4 + 0.01f * a_loc[c], l_safety);
            h_loc[8 + c]  = sanitize_f32_gpu(0.99f * h8 + 0.01f * a_loc[4 + c], l_safety);
            h_loc[12 + c] = sanitize_f32_gpu(0.95f * h12 + 0.05f * 0.5f * (fabs(a_loc[c]) + fabs(a_loc[4 + c])), l_safety);
        }
        for (int c = 0; c < 16; ++c) trace_h[base16 + uint(c)] = h_loc[c];

        // Local self-consistency error + receptor-local external sensory error (never broadcast!)
        float err_sq = 0.0f;
        float err_vec[4];
        for (int c = 0; c < 4; ++c) {
            float p_c = sanitize_f32_gpu(pred_prev[base4 + uint(c)], l_safety);
            float e_local = sanitize_f32_gpu(a_loc[c] - p_c, l_safety);
            err_sq += e_local * e_local;
            if (is_receptor) {
                err_vec[c] = clamp(sanitize_f32_gpu(params.ext_err_receptor[c], l_safety), -1.0f, 1.0f);
            } else {
                err_vec[c] = clamp(e_local, -1.0f, 1.0f);
            }
        }
        float local_err = sanitize_f32_gpu(sqrt(err_sq) * 0.5f, l_safety);
        l_perr = ulong(rint(clamp(local_err, 0.0f, 100.0f) * 1000000.0f));

        if (clamp_m) {
            m0 = m1 = m2 = m3 = 0.0f;
        } else if (!sever_a_to_m) {
            float ext_sal = fabs(a_loc[2]) + fabs(a_loc[3]);
            float err_mag = is_receptor
                ? 0.25f * (fabs(err_vec[0]) + fabs(err_vec[1]) + fabs(err_vec[2]) + fabs(err_vec[3]))
                : local_err;
            float surprise_in = tanh(0.5f * err_mag + 0.5f * ext_sal);
            m3 = clamp(sanitize_f32_gpu(0.9f * m3 + 0.1f * surprise_in, l_safety), -1.0f, 1.0f);
            float mean_mag = 0.25f * (h_loc[12] + h_loc[13] + h_loc[14] + h_loc[15]);
            m0 = clamp(sanitize_f32_gpu(0.95f * m0 + 0.05f * (0.5f * m3 - 0.5f * (mean_mag - 0.5f)), l_safety), -1.0f, 1.0f);
            m1 = clamp(sanitize_f32_gpu(0.9f * m1 + 0.1f * (2.0f * m3 - 0.25f), l_safety), -1.0f, 1.0f);
            m2 = clamp(sanitize_f32_gpu(0.95f * m2 + 0.05f * (mean_mag - 0.5f - 0.3f * m3), l_safety), -1.0f, 1.0f);
        }
        mod_m[base4 + 0u] = m0;
        mod_m[base4 + 1u] = m1;
        mod_m[base4 + 2u] = m2;
        mod_m[base4 + 3u] = m3;

        // Channel-aligned R2 parametric plasticity
        if (!freeze_plast && (params.law == 2u || params.law == 3u || params.law == 4u)) {
            if (meta[gid].r_micro >= kCostWp02Plast) {
                float p_gate = use_m_to_a ? sigmoid_f32(2.0f * m1) : 0.5f;
                bool any_active = false;
                for (int k = 0; k < 16; ++k) {
                    float hk = h_loc[k];
                    float th_k = sanitize_f32_gpu(theta[base16 + uint(k)], l_safety);
                    if (fabs(hk) > 1e-5f) {
                        any_active = true;
                        float drive = err_vec[k & 3];
                        float dth = p_gate * (0.02f * drive * hk - 0.002f * fabs(hk) * th_k);
                        theta[base16 + uint(k)] = clamp(sanitize_f32_gpu(th_k + dth, l_safety), -kThetaBound, kThetaBound);
                    } else {
                        theta[base16 + uint(k)] = th_k;
                    }
                }
                if (any_active) {
                    meta[gid].r_micro -= kCostWp02Plast;
                    l_p_deb = ulong(kCostWp02Plast);
                    l_p_upd = 1UL;
                }
            }
        }

        // R3 (activity/modulation-modulated random single-field edits) vs R3_YOKED (approximate band-calibrated control)
        if (!freeze_plast && (params.law == 3u || params.law == 4u) && params.r3_base_mut_u32 > 0u) {
            float mult = 1.0f;
            if (params.law == 3u) {
                float p_gate = use_m_to_a ? sigmoid_f32(2.0f * m1) : 0.5f;
                float surp = use_m_to_a ? max(0.0f, m3) : 0.0f;
                mult = 0.2f + 1.8f * p_gate * (0.5f + 0.5f * surp);
            } else {
                mult = (x < 8u) ? 0.70f : 0.55f;
            }
            float eff_f = min(float(params.r3_base_mut_u32) * mult, 4294967040.0f);
            uint eff_prob = uint(eff_f);

            for (uint k = 0; k < kF3Slots; ++k) {
                uint4 o = philox_domain(params.seed_lo, params.seed_hi,
                                        params.epoch_lo, params.epoch_hi,
                                        params.phase, gid, PURPOSE_F3_POST_MUT, k);
                if (o.x < eff_prob) {
                    uint field = o.y % 6u;
                    uint old_w = ops[base16 + k];
                    uint w = old_w;
                    uint draw = o.z;
                    if (field == 0u)      w = (w & ~0x7u) | (draw % 6u);
                    else if (field == 1u) w = (w & ~(0xFu << 3)) | ((draw & 0xFu) << 3);
                    else if (field == 2u) w = (w & ~(0xFu << 7)) | ((draw & 0xFu) << 7);
                    else if (field == 3u) w = (w & ~(0xFFu << 11)) | ((draw & 0xFFu) << 11);
                    else if (field == 4u) w = (w & ~(0xFFu << 19)) | ((draw & 0xFFu) << 19);
                    else                  w = (w & ~(0xFu << 27)) | ((draw & 0xFu) << 27);
                    ops[base16 + k] = w;
                    l_s_prop++;
                    if (w != old_w) {
                        l_s_eff++;
                        if (x < 8u) l_s_near++;
                        else l_s_int++;
                    } else {
                        l_s_noop++;
                    }
                }
            }
        }
    }

    uint cbase = tg_id * kWp02CntStride;
    tg_reduce_add_u64(scratch, tid, tg_size, l_p_upd,  &tg_counters[cbase + 8u]);
    tg_reduce_add_u64(scratch, tid, tg_size, l_s_prop, &tg_counters[cbase + 9u]);
    tg_reduce_add_u64(scratch, tid, tg_size, l_p_deb,  &tg_counters[cbase + 10u]);
    tg_reduce_add_u64(scratch, tid, tg_size, l_perr,   &tg_counters[cbase + 11u]);
    tg_reduce_add_u64(scratch, tid, tg_size, l_quiet,  &tg_counters[cbase + 12u]);
    tg_reduce_add_u64(scratch, tid, tg_size, l_s_eff,  &tg_counters[cbase + 13u]);
    tg_reduce_add_u64(scratch, tid, tg_size, l_s_noop, &tg_counters[cbase + 14u]);
    tg_reduce_add_u64(scratch, tid, tg_size, l_s_near, &tg_counters[cbase + 15u]);
    tg_reduce_add_u64(scratch, tid, tg_size, l_s_int,  &tg_counters[cbase + 16u]);
    tg_reduce_or_u64 (scratch, tid, tg_size, l_safety, &tg_counters[cbase + 17u]);
}
