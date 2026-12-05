#include <metal_stdlib>
using namespace metal;

#pragma METAL FP_CONTRACT OFF

struct RD2DParams {
    uint W;
    uint H;
};

kernel void rd_2d_step(
    device const float* u_in [[buffer(0)]],
    device const float* v_in [[buffer(1)]],
    device float* u_out [[buffer(2)]],
    device float* v_out [[buffer(3)]],
    constant RD2DParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= p.W || gid.y >= p.H) return;
    uint W = p.W;
    uint H = p.H;
    uint xm = (gid.x + W - 1) % W;
    uint xp = (gid.x + 1) % W;
    uint ym = (gid.y + H - 1) % H;
    uint yp = (gid.y + 1) % H;
    uint idx = gid.y * W + gid.x;

    float uc = u_in[idx];
    float vc = v_in[idx];
    float avg = 0.25f * (u_in[gid.y * W + xm] + u_in[gid.y * W + xp] +
                         u_in[ym * W + gid.x] + u_in[yp * W + gid.x]);
    float lap = avg - uc;
    float uth = (vc + 0.07f) / 0.78f;
    float du = 14.0f * uc * (1.0f - uc) * (uc - uth) + 0.85f * lap;
    float dv = 0.45f * (uc - 0.85f * vc);
    u_out[idx] = clamp(uc + 0.04f * du, 0.0f, 1.0f);
    v_out[idx] = clamp(vc + 0.04f * dv, 0.0f, 1.0f);
}

struct CSRParams {
    uint N;
};

kernel void rd_csr_step(
    device const ulong* row_ptr [[buffer(0)]],
    device const uint* src [[buffer(1)]],
    device const float* u_in [[buffer(2)]],
    device const float* v_in [[buffer(3)]],
    device float* u_out [[buffer(4)]],
    device float* v_out [[buffer(5)]],
    constant CSRParams& p [[buffer(6)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.N) return;
    ulong e0 = row_ptr[gid];
    ulong e1 = row_ptr[gid + 1];
    uint deg = (uint)(e1 - e0);
    float inv_d = deg > 0 ? (1.0f / (float)deg) : 0.0f;

    float nbr_avg = 0.0f;
    for (ulong e = e0; e < e1; ++e) {
        nbr_avg += inv_d * u_in[src[e]];
    }
    float u = u_in[gid];
    float v = v_in[gid];
    float lap = nbr_avg - u;
    float uth = (v + 0.07f) / 0.78f;
    float du = 14.0f * u * (1.0f - u) * (u - uth) + 0.85f * lap;
    float dv = 0.45f * (u - 0.85f * v);
    u_out[gid] = clamp(u + 0.04f * du, 0.0f, 1.0f);
    v_out[gid] = clamp(v + 0.04f * dv, 0.0f, 1.0f);
}
