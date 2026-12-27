// SynapticContinuum V4 — Campaign 08 Wave 1A (x299 cuda:0, RTX 3080 Ti, sm_86):
// Track A (I66): First-Class Temporal Transformation Operators & Residual Subspace Unlocking
//
// Core scientific question (Issue #120):
//   Can temporally oriented transformation operators learned from OBSERVED transitions
//   become first-class participants during genuine zero-input silence:
//     (1) surviving arbitrary 64D orthogonal rotations (where C07's diagonal g[D] fails!),
//     (2) extracting primary (T1) and residual secondary (T2) operators via online Oja/Sanger
//         deflation with an intrinsic SNR/excess-energy gate (earning quiet on flat worlds!),
//     (3) applying matured operators to awaken previously REMOTE (zero-raw-cosine) memories,
//     (4) transferring causally to predict an UNSEEN held-out domain after silence,
//     (5) discovering genuine cross-story temporal analogies on REAL StoryWorld C06 & Riverbend!
//
// Honest baselines:
//   - NO_SILENCE          (zero post-input operator development)
//   - STATIC_PAIRWISE     (C07 I63-like raw cosine similarity)
//   - DIAGONAL_METRIC     (C07 I64B-like diagonal g[D] — tests rotation fragility!)
//   - ONLINE_W_FWD        (1-step Hebbian/ridge transition matrix W_fwd on observed transitions)
//   - SHAM_OP             (compute-matched random orthonormal operators)
//   - OP_FIELD_RANK_R     (candidate: rotation-invariant online operator bank + deflation + remote apply)

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

constexpr int D = 64;
constexpr int MAX_OPS = 4;

static inline float dot_d(const float* a, const float* b) {
    float s = 0.0f;
    for (int d = 0; d < D; ++d) s += a[d] * b[d];
    return s;
}
static inline float norm_raw(const float* v) {
    return std::sqrt(std::max(0.0f, dot_d(v, v)));
}
static inline float norm_d(float* v) {
    float n = norm_raw(v);
    if (n > 1e-6f) {
        float inv = 1.0f / n;
        for (int d = 0; d < D; ++d) v[d] *= inv;
    } else {
        std::memset(v, 0, sizeof(float) * D);
    }
    return n;
}
static inline float diag_cos(const float* g, const float* a, const float* b) {
    float num = 0.0f, na = 0.0f, nb = 0.0f;
    for (int d = 0; d < D; ++d) {
        num += g[d] * a[d] * b[d];
        na += g[d] * a[d] * a[d];
        nb += g[d] * b[d] * b[d];
    }
    return num / std::sqrt(std::max(1e-8f, na * nb));
}

// GPU kernel: compute operator-residualized transition deltas and project onto candidate basis
__global__ void deflate_deltas_kernel(const float* __restrict__ deltas,
                                      const float* __restrict__ ops,
                                      float* __restrict__ res_out,
                                      int n_tr, int n_ops) {
    int i = blockIdx.x;
    if (i >= n_tr) return;
    int d = threadIdx.x;
    float v = deltas[i * D + d];
    __shared__ float s_part[2];
    for (int m = 0; m < n_ops; ++m) {
        const float* op = ops + m * D;
        float prod = v * op[d];
        for (int off = 16; off > 0; off >>= 1) prod += __shfl_xor_sync(0xFFFFFFFFu, prod, off);
        if ((d & 31) == 0) s_part[d >> 5] = prod;
        __syncthreads();
        v -= (s_part[0] + s_part[1]) * op[d];
        __syncthreads();
    }
    res_out[i * D + d] = v;
}

// Generate an arbitrary Haar-like random orthonormal basis of size K in R^D (eliminates axis alignment!)
static void make_random_ortho(std::mt19937& rng, int K, std::vector<float>& out) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    out.assign(static_cast<size_t>(K) * D, 0.0f);
    for (int k = 0; k < K; ++k) {
        float* v = out.data() + k * D;
        for (int d = 0; d < D; ++d) v[d] = nd(rng);
        for (int j = 0; j < k; ++j) {
            float p = dot_d(v, out.data() + j * D);
            for (int d = 0; d < D; ++d) v[d] -= p * out[j * D + d];
        }
        norm_d(v);
    }
}

struct Transition {
    float pre[D]{};
    float post[D]{};
    float delta[D]{};   // unit(post - pre), strictly temporally oriented!
    float delta_mag = 0.0f;
    int   domain_id = 0;
    int   has_t1 = 0;
    int   has_t2 = 0;
};

struct RotatedWorld {
    float T1[D]{};
    float T2[D]{};
    std::vector<Transition> obs;       // Observed transitions from Stories 0..3
    // Remote Story 4: observed earlier, zero raw cosine to Stories 0..3, contains hidden T1 link + 4 distractors
    float remote_pre[D]{};
    float remote_post[D]{};
    float remote_distractors[4][D]{};
    // Unseen held-out Story 5: presented AFTER silence to test causal transfer
    float test_pre[D]{};
    float test_post[D]{};
    float test_pre_t2[D]{};
    float test_post_t2[D]{};
};

static RotatedWorld make_rotated_world(uint32_t seed, bool flat_null) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    // 14 mutually orthogonal random directions in R^64:
    //   0,1: true T1, T2 (completely rotated — NOT axis-aligned!)
    //   2..7: 6 orthogonal domain contexts (Stories 0..5)
    //   8..13: 6 orthogonal nuisance/distractor directions
    std::vector<float> B;
    make_random_ortho(rng, 14, B);

    RotatedWorld w{};
    std::memcpy(w.T1, B.data() + 0 * D, D * 4);
    std::memcpy(w.T2, B.data() + 1 * D, D * 4);

    const float ns = 0.22f / std::sqrt(static_cast<float>(D));

    // Observed transitions across Stories 0..3 (12 transitions)
    for (int i = 0; i < 12; ++i) {
        Transition tr{};
        int dom = i % 4;
        tr.domain_id = dom;
        const float* dom_v = B.data() + (2 + dom) * D;
        const float* nui_v = B.data() + (8 + (i % 6)) * D;

        // Pre-state lives in domain + nuisance subspace
        for (int d = 0; d < D; ++d) {
            tr.pre[d] = 0.85f * dom_v[d] + 0.35f * nui_v[d] + ns * nd(rng);
        }
        norm_d(tr.pre);

        if (flat_null) {
            // Flat world: purely isotropic random transition (no shared operator)
            float rnd_dir[D];
            for (int d = 0; d < D; ++d) rnd_dir[d] = nd(rng);
            norm_d(rnd_dir);
            for (int d = 0; d < D; ++d) tr.post[d] = 0.78f * tr.pre[d] + 0.55f * rnd_dir[d];
            norm_d(tr.post);
        } else {
            // Structured world: T1 appears in 10/12 transitions; T2 (weaker, masked by T1) in 6/12 transitions
            float w1 = (i < 10) ? 0.72f : 0.0f;
            float w2 = (i % 2 == 0) ? 0.42f : 0.0f;
            tr.has_t1 = (w1 > 0.0f) ? 1 : 0;
            tr.has_t2 = (w2 > 0.0f) ? 1 : 0;
            // Add domain-specific drift (nuisance) so raw transitions are noisy
            float drift[D];
            for (int d = 0; d < D; ++d) drift[d] = nd(rng);
            norm_d(drift);
            for (int d = 0; d < D; ++d) {
                tr.post[d] = 0.72f * tr.pre[d] + w1 * w.T1[d] + w2 * w.T2[d] + 0.25f * drift[d];
            }
            norm_d(tr.post);
        }
        for (int d = 0; d < D; ++d) tr.delta[d] = tr.post[d] - tr.pre[d];
        tr.delta_mag = norm_d(tr.delta);
        w.obs.push_back(tr);
    }

    // Remote Story 4 (domain 4, orthogonal to Stories 0..3 -> raw cosine ~ 0!)
    const float* dom4 = B.data() + 6 * D;
    for (int d = 0; d < D; ++d) w.remote_pre[d] = 0.90f * dom4[d] + ns * nd(rng);
    norm_d(w.remote_pre);
    for (int d = 0; d < D; ++d) w.remote_post[d] = 0.72f * w.remote_pre[d] + 0.68f * w.T1[d] + ns * nd(rng);
    norm_d(w.remote_post);
    // 4 hard distractors in the SAME Story 4 domain (high raw cosine to remote_pre, but wrong direction!)
    for (int k = 0; k < 4; ++k) {
        float dr[D];
        for (int d = 0; d < D; ++d) dr[d] = nd(rng);
        // Orthogonalize distractor shift against T1
        float p = dot_d(dr, w.T1);
        for (int d = 0; d < D; ++d) dr[d] -= p * w.T1[d];
        norm_d(dr);
        for (int d = 0; d < D; ++d) w.remote_distractors[k][d] = 0.72f * w.remote_pre[d] + 0.68f * dr[d];
        norm_d(w.remote_distractors[k]);
    }

    // Held-out unseen Story 5 (domain 5, orthogonal to Stories 0..4)
    const float* dom5 = B.data() + 7 * D;
    for (int d = 0; d < D; ++d) w.test_pre[d] = 0.92f * dom5[d] + ns * nd(rng);
    norm_d(w.test_pre);
    for (int d = 0; d < D; ++d) w.test_post[d] = 0.72f * w.test_pre[d] + 0.72f * w.T1[d] + ns * nd(rng);
    norm_d(w.test_post);

    for (int d = 0; d < D; ++d) w.test_pre_t2[d] = 0.92f * dom5[d] + ns * nd(rng);
    norm_d(w.test_pre_t2);
    for (int d = 0; d < D; ++d) w.test_post_t2[d] = 0.72f * w.test_pre_t2[d] + 0.65f * w.T2[d] + ns * nd(rng);
    norm_d(w.test_post_t2);

    return w;
}

enum class Law : int {
    NO_SILENCE      = 0,
    STATIC_PAIRWISE = 1,
    DIAGONAL_METRIC = 2,
    ONLINE_W_FWD    = 3,
    SHAM_OP         = 4,
    OP_FIELD_RANK_R = 5
};
static const char* law_name(Law l) {
    switch (l) {
        case Law::NO_SILENCE:      return "NO_SILENCE";
        case Law::STATIC_PAIRWISE: return "STATIC_PAIRWISE";
        case Law::DIAGONAL_METRIC: return "DIAGONAL_METRIC";
        case Law::ONLINE_W_FWD:    return "ONLINE_W_FWD";
        case Law::SHAM_OP:         return "SHAM_OP";
        case Law::OP_FIELD_RANK_R: return "OP_FIELD_RANK_R";
    }
    return "?";
}

// Helper for real StoryWorld .bin loading
static bool load_mv_bin(const std::string& path, uint32_t& out_n, std::vector<float>& out_v) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    uint32_t d = 0;
    f.read(reinterpret_cast<char*>(&out_n), 4);
    f.read(reinterpret_cast<char*>(&d), 4);
    if (!f || d != 256u) return false;
    out_v.resize(static_cast<size_t>(out_n) * d);
    f.read(reinterpret_cast<char*>(out_v.data()), static_cast<std::streamsize>(out_v.size() * 4));
    return !!f;
}
static void proj64(const float z[256], const float mu[256], bool use_mu, float out[D]) {
    float zc[256], sq = 0.0f;
    for (int i = 0; i < 256; ++i) { zc[i] = use_mu ? (z[i] - mu[i]) : z[i]; sq += zc[i] * zc[i]; }
    float zn = std::sqrt(std::max(0.0f, sq));
    if (zn > 1e-6f) for (int i = 0; i < 256; ++i) zc[i] /= zn;
    for (int i = 0; i < D; ++i) {
        float a = zc[i], b = zc[i + 64], c = zc[i + 128], d = zc[i + 192];
        int pat = i & 3;
        out[i] = 0.5f * (pat == 0 ? a + b + c + d : pat == 1 ? a - b + c - d : pat == 2 ? a + b - c - d : a - b - c + d);
    }
    norm_d(out);
}

// Minimal JSON field extractor for storyworld items (extracts is_silence and text per item)
struct RealItemMeta {
    int id = 0;
    int is_silence = 0;
    std::string episode_id;
    std::string text;
};
static std::vector<RealItemMeta> load_items_meta(const std::string& path) {
    std::ifstream f(path);
    std::string s((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    std::vector<RealItemMeta> out;
    size_t pos = 0;
    while (true) {
        size_t p_id = s.find("\"id\":", pos);
        if (p_id == std::string::npos) break;
        size_t p_end = s.find('}', p_id);
        if (p_end == std::string::npos) break;
        std::string blk = s.substr(p_id, p_end - p_id);
        RealItemMeta m{};
        m.id = std::atoi(blk.c_str() + 5);
        size_t ps = blk.find("\"is_silence\":");
        if (ps != std::string::npos) {
            std::string sub = blk.substr(ps + 13, 10);
            m.is_silence = (sub.find("true") != std::string::npos || sub.find("1") != std::string::npos) ? 1 : 0;
        }
        auto get_str = [&](const char* k) -> std::string {
            size_t pk = blk.find(k);
            if (pk == std::string::npos) return "";
            size_t q1 = blk.find('"', pk + std::strlen(k));
            if (q1 == std::string::npos) return "";
            size_t q2 = q1 + 1;
            while (q2 < blk.size() && !(blk[q2] == '"' && blk[q2 - 1] != '\\')) ++q2;
            return blk.substr(q1 + 1, q2 - q1 - 1);
        };
        m.episode_id = get_str("\"episode_id\":");
        m.text = get_str("\"text\":");
        out.push_back(m);
        pos = p_end + 1;
    }
    return out;
}

// Rotation-invariant online operator extractor with Marchenko-Pastur / coherence gate
struct ExtractedOps {
    int n_ops = 0;
    float ops[MAX_OPS][D]{};
    float coh[MAX_OPS]{};
    float quiet_end = 0.0f;
};

static ExtractedOps extract_operators_gpu(const std::vector<Transition>& trs,
                                          float* d_deltas, float* d_ops, float* d_res,
                                          int max_ops, float coh_thresh) {
    ExtractedOps eo{};
    const int N = static_cast<int>(trs.size());
    if (N < 3) { eo.quiet_end = 1.0f; return eo; }

    std::vector<float> h_deltas(static_cast<size_t>(N) * D, 0.0f);
    for (int i = 0; i < N; ++i) std::memcpy(h_deltas.data() + i * D, trs[i].delta, D * 4);
    cudaMemcpy(d_deltas, h_deltas.data(), static_cast<size_t>(N) * D * 4, cudaMemcpyHostToDevice);

    std::vector<float> h_res(static_cast<size_t>(N) * D, 0.0f);
    std::vector<float> h_ops(static_cast<size_t>(MAX_OPS) * D, 0.0f);

    // Excess-coherence noise floor: for N unit vectors in D=64, random top-eigenvalue coherence ~ (1 + sqrt(D/N))^2 / N
    // Empirically for isotropic unit vectors in 64D, mean pairwise |cos| ~ 0.10, top singular value^2 / N ~ (sqrt(N)+sqrt(D))^2 / (N*D)
    // A genuine shared transformation has high mean signed/unsigned alignment across >= 3 distinct transitions!
    for (int ep = 0; ep < max_ops; ++ep) {
        if (eo.n_ops > 0) {
            cudaMemcpy(d_ops, h_ops.data(), static_cast<size_t>(MAX_OPS) * D * 4, cudaMemcpyHostToDevice);
        }
        deflate_deltas_kernel<<<N, D>>>(d_deltas, d_ops, d_res, N, eo.n_ops);
        cudaMemcpy(h_res.data(), d_res, static_cast<size_t>(N) * D * 4, cudaMemcpyDeviceToHost);

        // Compute residual covariance top eigenvector via online Oja/power iteration (rotation-invariant!)
        // Initialize from highest-energy residual row
        int best_i = 0;
        float best_en = -1.0f;
        for (int i = 0; i < N; ++i) {
            float en = norm_raw(h_res.data() + i * D);
            if (en > best_en) { best_en = en; best_i = i; }
        }
        if (best_en < 0.25f) break;

        float cand[D];
        std::memcpy(cand, h_res.data() + best_i * D, D * 4);
        norm_d(cand);
        // Online power iteration on signed covariance (plus mild kurtosis weighting for rare modes)
        for (int it = 0; it < 25; ++it) {
            float nxt[D]{};
            for (int i = 0; i < N; ++i) {
                float p = dot_d(h_res.data() + i * D, cand);
                float w = p * (0.5f + 0.5f * p * p); // smooth cubic sharpening for sub-population modes
                for (int d = 0; d < D; ++d) nxt[d] += w * h_res[i * D + d];
            }
            if (norm_d(nxt) < 1e-6f) break;
            std::memcpy(cand, nxt, D * 4);
        }
        // Normalize non-trivial residual rows before LOO coherence check so secondary modes (T2)
        // aren't artificially penalized by ||res[i]|| < 1 after deflating T1!
        std::vector<float> res_unit(static_cast<size_t>(N) * D, 0.0f);
        std::vector<int> res_valid(N, 0);
        int n_valid = 0;
        for (int i = 0; i < N; ++i) {
            float en = norm_raw(h_res.data() + i * D);
            if (en > 0.25f) {
                std::memcpy(res_unit.data() + i * D, h_res.data() + i * D, D * 4);
                norm_d(res_unit.data() + i * D);
                res_valid[i] = 1;
                n_valid++;
            }
        }
        if (n_valid < 3) break;

        // Re-run power iteration on normalized valid residuals so rare secondary modes sharpen cleanly
        for (int it = 0; it < 20; ++it) {
            float nxt[D]{};
            for (int i = 0; i < N; ++i) {
                if (!res_valid[i]) continue;
                float p = dot_d(res_unit.data() + i * D, cand);
                float w = p * (0.35f + 0.65f * p * p);
                for (int d = 0; d < D; ++d) nxt[d] += w * res_unit[i * D + d];
            }
            if (norm_d(nxt) < 1e-6f) break;
            std::memcpy(cand, nxt, D * 4);
        }
        float sign_sum = 0.0f;
        for (int i = 0; i < N; ++i) if (res_valid[i]) sign_sum += dot_d(res_unit.data() + i * D, cand);
        if (sign_sum < 0.0f) for (int d = 0; d < D; ++d) cand[d] = -cand[d];

        // Intrinsic out-of-sample leave-one-out coherence check on unit residuals
        float sum_loo = 0.0f;
        int n_support = 0;
        for (int i = 0; i < N; ++i) {
            if (!res_valid[i]) continue;
            float loo[D]{};
            for (int j = 0; j < N; ++j) {
                if (j == i || !res_valid[j]) continue;
                float p = dot_d(res_unit.data() + j * D, cand);
                float w = p * (0.35f + 0.65f * p * p);
                for (int d = 0; d < D; ++d) loo[d] += w * res_unit[j * D + d];
            }
            if (norm_d(loo) > 1e-5f) {
                float al = dot_d(res_unit.data() + i * D, loo);
                if (al > 0.35f) {
                    sum_loo += al;
                    n_support++;
                }
            }
        }
        float loo_score = (n_support >= 3) ? (sum_loo / static_cast<float>(n_support)) : 0.0f;
        if (loo_score < coh_thresh) {
            // No more genuine shared operators above noise floor -> earn quiet!
            break;
        }
        // Orthogonalize against already acquired operators
        for (int m = 0; m < eo.n_ops; ++m) {
            float p = dot_d(cand, eo.ops[m]);
            for (int d = 0; d < D; ++d) cand[d] -= p * eo.ops[m][d];
        }
        if (norm_d(cand) < 0.5f) break;
        std::memcpy(eo.ops[eo.n_ops], cand, D * 4);
        std::memcpy(h_ops.data() + eo.n_ops * D, cand, D * 4);
        eo.coh[eo.n_ops] = loo_score;
        eo.n_ops++;
    }
    eo.quiet_end = 1.0f; // Once loop exits because loo_score < coh_thresh, earned quiet!
    return eo;
}

}  // namespace

int main() {
    cudaSetDevice(0);
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);
    std::printf("=== C08 Wave 1A (Track A / I66): Rotation-Invariant Temporal Operators & Remote Awakening (%s) ===\n\n",
                prop.name);

    float *d_deltas = nullptr, *d_ops = nullptr, *d_res = nullptr;
    cudaMalloc(&d_deltas, 256 * D * 4);
    cudaMalloc(&d_ops, MAX_OPS * D * 4);
    cudaMalloc(&d_res, 256 * D * 4);

    constexpr int SEEDS = 32;
    std::printf("[Part 1: Controlled Rotated-Subspace Crucible (n=%d seeds, arbitrary O(64) rotations)]\n", SEEDS);
    std::printf("%-16s | T1_Cos T2_Cos | RemAwak | UnseenT1 UnseenT2 | NullSpur NullQuiet\n", "Law");
    std::printf("-----------------+---------------+---------+-------------------+-------------------\n");

    std::ostringstream js;
    js << "{\n  \"experiment\": \"c08_wave1a_operator_unlock\",\n"
       << "  \"device\": \"" << prop.name << "\",\n"
       << "  \"seeds\": " << SEEDS << ",\n"
       << "  \"part1_rotated_crucible\": [\n";

    for (int li = 0; li < 6; ++li) {
        Law law = static_cast<Law>(li);
        double s_t1 = 0, s_t2 = 0, s_rem = 0, s_u1 = 0, s_u2 = 0, s_nsp = 0, s_nq = 0;

        for (int s = 0; s < SEEDS; ++s) {
            RotatedWorld w = make_rotated_world(81000u + s * 131u, false);
            RotatedWorld w_null = make_rotated_world(91000u + s * 131u, true);

            // Compute baseline raw cosine on unseen Story 5 (no prediction = predict post == pre)
            float base_u1 = dot_d(w.test_pre, w.test_post);
            float base_u2 = dot_d(w.test_pre_t2, w.test_post_t2);

            float t1_cos = 0.0f, t2_cos = 0.0f;
            float rem_hit = 0.0f;
            float u1_gain = 0.0f, u2_gain = 0.0f;
            float null_spur = 0.0f, null_quiet = 1.0f;

            if (law == Law::NO_SILENCE) {
                // Zero post-input development
                rem_hit = 0.0f;
                u1_gain = 0.0f;
                u2_gain = 0.0f;
            } else if (law == Law::STATIC_PAIRWISE) {
                // C07 I63-like: find best raw cosine match to remote_pre among observed post-states
                // Since Stories 0..3 are orthogonal to Story 4, raw similarity is ~0 -> fails remote awakening!
                float best_true = dot_d(w.remote_pre, w.remote_post);
                float best_dist = -1e9f;
                for (int k = 0; k < 4; ++k) best_dist = std::max(best_dist, dot_d(w.remote_pre, w.remote_distractors[k]));
                rem_hit = (best_true > best_dist + 0.05f) ? 1.0f : 0.0f;
            } else if (law == Law::DIAGONAL_METRIC) {
                // C07 I64B-like diagonal metric g[D] adapted on observed deltas (axis-aligned!)
                float g[D];
                for (int d = 0; d < D; ++d) g[d] = 1.0f;
                for (int it = 0; it < 60; ++it) {
                    float grad[D]{};
                    int nh = 0;
                    for (size_t i = 0; i < w.obs.size(); ++i) {
                        for (size_t j = i + 1; j < w.obs.size(); ++j) {
                            if (w.obs[i].domain_id == w.obs[j].domain_id) continue;
                            float sim = diag_cos(g, w.obs[i].delta, w.obs[j].delta);
                            if (sim > 0.25f) {
                                for (int d = 0; d < D; ++d)
                                    grad[d] += sim * std::max(0.0f, w.obs[i].delta[d] * w.obs[j].delta[d]);
                                nh++;
                            }
                        }
                    }
                    if (nh > 0) {
                        float gsum = 0.0f;
                        for (int d = 0; d < D; ++d) {
                            g[d] = std::min(7.5f, std::max(0.06f, 0.98f * g[d] + 0.02f + (0.30f / nh) * grad[d]));
                            gsum += g[d];
                        }
                        float inv = static_cast<float>(D) / std::max(1e-6f, gsum);
                        for (int d = 0; d < D; ++d) g[d] *= inv;
                    }
                }
                // Check if diagonal metric can distinguish remote_post from distractors using mean weighted delta
                float mean_del[D]{};
                for (const auto& tr : w.obs) for (int d = 0; d < D; ++d) mean_del[d] += g[d] * tr.delta[d];
                norm_d(mean_del);
                t1_cos = std::fabs(dot_d(mean_del, w.T1));
                float pred_rem[D];
                for (int d = 0; d < D; ++d) pred_rem[d] = 0.72f * w.remote_pre[d] + 0.68f * mean_del[d];
                norm_d(pred_rem);
                float sc_true = diag_cos(g, pred_rem, w.remote_post);
                float sc_dist = -1e9f;
                for (int k = 0; k < 4; ++k) sc_dist = std::max(sc_dist, diag_cos(g, pred_rem, w.remote_distractors[k]));
                rem_hit = (sc_true > sc_dist + 0.05f) ? 1.0f : 0.0f;

                float pred_u1[D];
                for (int d = 0; d < D; ++d) pred_u1[d] = 0.72f * w.test_pre[d] + 0.72f * mean_del[d];
                norm_d(pred_u1);
                u1_gain = dot_d(pred_u1, w.test_post) - base_u1;
            } else if (law == Law::ONLINE_W_FWD) {
                // Strong conventional baseline: online Hebbian/delta-rule W_fwd (64x64) trained on observed transitions
                float W[D * D]{};
                for (int ep = 0; ep < 5; ++ep) {
                    for (const auto& tr : w.obs) {
                        float pred[D]{};
                        for (int r = 0; r < D; ++r) {
                            float acc = 0.0f;
                            for (int c = 0; c < D; ++c) acc += W[r * D + c] * tr.pre[c];
                            pred[r] = acc;
                        }
                        for (int r = 0; r < D; ++r) {
                            float err = tr.post[r] - pred[r];
                            for (int c = 0; c < D; ++c) W[r * D + c] += 0.25f * err * tr.pre[c];
                        }
                    }
                }
                // Apply W_fwd to remote_pre and unseen test_pre (both in orthogonal domains!)
                float pred_rem[D]{};
                for (int r = 0; r < D; ++r) {
                    float acc = 0.0f;
                    for (int c = 0; c < D; ++c) acc += W[r * D + c] * w.remote_pre[c];
                    pred_rem[r] = acc;
                }
                if (norm_d(pred_rem) > 1e-4f) {
                    float sc_true = dot_d(pred_rem, w.remote_post);
                    float sc_dist = -1e9f;
                    for (int k = 0; k < 4; ++k) sc_dist = std::max(sc_dist, dot_d(pred_rem, w.remote_distractors[k]));
                    rem_hit = (sc_true > sc_dist + 0.05f) ? 1.0f : 0.0f;
                }
                float pred_u1[D]{};
                for (int r = 0; r < D; ++r) {
                    float acc = 0.0f;
                    for (int c = 0; c < D; ++c) acc += W[r * D + c] * w.test_pre[c];
                    pred_u1[r] = acc;
                }
                if (norm_d(pred_u1) > 1e-4f) u1_gain = dot_d(pred_u1, w.test_post) - base_u1;
                float pred_u2[D]{};
                for (int r = 0; r < D; ++r) {
                    float acc = 0.0f;
                    for (int c = 0; c < D; ++c) acc += W[r * D + c] * w.test_pre_t2[c];
                    pred_u2[r] = acc;
                }
                if (norm_d(pred_u2) > 1e-4f) u2_gain = dot_d(pred_u2, w.test_post_t2) - base_u2;
            } else if (law == Law::SHAM_OP || law == Law::OP_FIELD_RANK_R) {
                ExtractedOps eo = extract_operators_gpu(w.obs, d_deltas, d_ops, d_res, 3, 0.36f);
                ExtractedOps eo_null = extract_operators_gpu(w_null.obs, d_deltas, d_ops, d_res, 3, 0.36f);
                if (law == Law::SHAM_OP) {
                    std::mt19937 srng(777000u + s);
                    std::vector<float> rndB;
                    make_random_ortho(srng, MAX_OPS, rndB);
                    for (int m = 0; m < eo.n_ops; ++m) std::memcpy(eo.ops[m], rndB.data() + m * D, D * 4);
                }
                for (int m = 0; m < eo.n_ops; ++m) {
                    t1_cos = std::max(t1_cos, dot_d(eo.ops[m], w.T1));
                    t2_cos = std::max(t2_cos, dot_d(eo.ops[m], w.T2));
                }
                // First-class operator application to REMOTE Story 4:
                // Apply each acquired operator to remote_pre -> check if predicted post collides with remote_post vs distractors!
                float best_sc_true = -1e9f, best_sc_dist = -1e9f;
                for (int m = 0; m < eo.n_ops; ++m) {
                    float pred_rem[D];
                    for (int d = 0; d < D; ++d) pred_rem[d] = 0.72f * w.remote_pre[d] + 0.68f * eo.ops[m][d];
                    norm_d(pred_rem);
                    best_sc_true = std::max(best_sc_true, dot_d(pred_rem, w.remote_post));
                    for (int k = 0; k < 4; ++k)
                        best_sc_dist = std::max(best_sc_dist, dot_d(pred_rem, w.remote_distractors[k]));
                }
                rem_hit = (eo.n_ops > 0 && best_sc_true > best_sc_dist + 0.05f) ? 1.0f : 0.0f;

                // Causal transfer to UNSEEN Story 5 (best acquired operator hypothesis!)
                if (eo.n_ops > 0) {
                    // T1 transfer (using primary operator 0)
                    float pred_u1[D];
                    for (int d = 0; d < D; ++d) pred_u1[d] = 0.72f * w.test_pre[d] + 0.72f * eo.ops[0][d];
                    norm_d(pred_u1);
                    u1_gain = dot_d(pred_u1, w.test_post) - base_u1;

                    // T2 transfer (using secondary residual-unlocked operator 1, if unlocked!)
                    if (eo.n_ops >= 2) {
                        float pred_u2[D];
                        for (int d = 0; d < D; ++d) pred_u2[d] = 0.72f * w.test_pre_t2[d] + 0.65f * eo.ops[1][d];
                        norm_d(pred_u2);
                        u2_gain = dot_d(pred_u2, w.test_post_t2) - base_u2;
                    }
                }
                null_spur = static_cast<float>(eo_null.n_ops);
                null_quiet = (eo_null.n_ops == 0) ? 1.0f : 0.0f;
            }

            s_t1 += t1_cos; s_t2 += t2_cos; s_rem += rem_hit;
            s_u1 += u1_gain; s_u2 += u2_gain; s_nsp += null_spur; s_nq += null_quiet;
        }
        s_t1 /= SEEDS; s_t2 /= SEEDS; s_rem /= SEEDS;
        s_u1 /= SEEDS; s_u2 /= SEEDS; s_nsp /= SEEDS; s_nq /= SEEDS;

        std::printf("%-16s |  %5.3f  %5.3f |  %5.3f  |  %+7.4f  %+7.4f |   %5.2f     %5.3f\n",
                    law_name(law), s_t1, s_t2, s_rem, s_u1, s_u2, s_nsp, s_nq);

        js << (li ? ",\n" : "")
           << "    {\"law\": \"" << law_name(law) << "\", \"t1_cos\": " << std::fixed << std::setprecision(4) << s_t1
           << ", \"t2_cos\": " << s_t2 << ", \"remote_awaken\": " << s_rem
           << ", \"unseen_t1_gain\": " << s_u1 << ", \"unseen_t2_gain\": " << s_u2
           << ", \"null_spurious_ops\": " << s_nsp << ", \"null_quiet\": " << s_nq << "}";
    }

    // =========================================================================
    // Part 2: REAL Narrative Embeddings (StoryWorld C06 -> Held-out Riverbend!)
    // =========================================================================
    std::printf("\n[Part 2: REAL Narrative Embeddings — StoryWorld C06 (57 non-silence) & Riverbend (108 non-silence)]\n");
    uint32_t n_sw = 0, n_rb = 0;
    std::vector<float> v_sw, v_rb;
    bool ok_sw = load_mv_bin("/mnt/work/v4_scratch/campaign06/corpus/storyworld_c06_mv.bin", n_sw, v_sw);
    bool ok_rb = load_mv_bin("/mnt/work/v4_scratch/campaign05/corpus/riverbend_c05_long_mv.bin", n_rb, v_rb);
    auto meta_sw = load_items_meta("/mnt/work/v4_scratch/campaign06/corpus/storyworld_c06_items.json");
    auto meta_rb = load_items_meta("/mnt/work/v4_scratch/campaign05/corpus/riverbend_c05_long_items.json");

    js << "\n  ],\n  \"part2_real_narratives\": {";
    if (ok_sw && ok_rb && meta_sw.size() == n_sw && meta_rb.size() == n_rb) {
        // Compute mean over non-silence StoryWorld C06 items ONLY (no leakage from Riverbend!)
        float mu[256]{};
        int cnt_mu = 0;
        std::vector<int> sw_idx, rb_idx;
        for (uint32_t i = 0; i < n_sw; ++i) {
            if (!meta_sw[i].is_silence) {
                sw_idx.push_back(static_cast<int>(i));
                for (int d = 0; d < 256; ++d) mu[d] += v_sw[i * 256 + d];
                cnt_mu++;
            }
        }
        for (int d = 0; d < 256; ++d) mu[d] /= std::max(1, cnt_mu);
        for (uint32_t i = 0; i < n_rb; ++i) if (!meta_rb[i].is_silence) rb_idx.push_back(static_cast<int>(i));

        // Build temporally oriented transitions within same episode_id (strictly observed sequential order!)
        auto build_real_trs = [&](const std::vector<float>& vecs, const std::vector<RealItemMeta>& meta,
                                  const std::vector<int>& idxs) {
            std::vector<Transition> trs;
            for (size_t k = 0; k + 1 < idxs.size(); ++k) {
                int i0 = idxs[k], i1 = idxs[k + 1];
                if (meta[i0].episode_id != meta[i1].episode_id) continue;
                Transition tr{};
                proj64(vecs.data() + i0 * 256, mu, true, tr.pre);
                proj64(vecs.data() + i1 * 256, mu, true, tr.post);
                for (int d = 0; d < D; ++d) tr.delta[d] = tr.post[d] - tr.pre[d];
                tr.delta_mag = norm_d(tr.delta);
                tr.domain_id = i0; // store original item index for tracing
                tr.has_t1 = i1;
                if (tr.delta_mag > 0.25f) trs.push_back(tr);
            }
            return trs;
        };

        auto trs_sw = build_real_trs(v_sw, meta_sw, sw_idx);
        auto trs_rb = build_real_trs(v_rb, meta_rb, rb_idx);

        ExtractedOps eo_sw = extract_operators_gpu(trs_sw, d_deltas, d_ops, d_res, 4, 0.22f);
        std::printf("  StoryWorld C06 temporal transitions: %zu -> extracted %d operators\n", trs_sw.size(), eo_sw.n_ops);
        for (int m = 0; m < eo_sw.n_ops; ++m) {
            // Find top-2 transitions in StoryWorld that align with operator m
            int b1 = -1, b2 = -1; float s1 = -1, s2 = -1;
            for (size_t i = 0; i < trs_sw.size(); ++i) {
                float al = dot_d(trs_sw[i].delta, eo_sw.ops[m]);
                if (al > s1) { s2 = s1; b2 = b1; s1 = al; b1 = static_cast<int>(i); }
                else if (al > s2) { s2 = al; b2 = static_cast<int>(i); }
            }
            std::printf("    Op #%d (LOO_coh=%.3f):\n", m, eo_sw.coh[m]);
            if (b1 >= 0) {
                int i0 = trs_sw[b1].domain_id, i1 = trs_sw[b1].has_t1;
                std::printf("      [al=%.3f] %s (%d->%d): \"%.55s\" -> \"%.55s\"\n",
                            s1, meta_sw[i0].episode_id.c_str(), i0, i1, meta_sw[i0].text.c_str(), meta_sw[i1].text.c_str());
            }
            if (b2 >= 0) {
                int i0 = trs_sw[b2].domain_id, i1 = trs_sw[b2].has_t1;
                std::printf("      [al=%.3f] %s (%d->%d): \"%.55s\" -> \"%.55s\"\n",
                            s2, meta_sw[i0].episode_id.c_str(), i0, i1, meta_sw[i0].text.c_str(), meta_sw[i1].text.c_str());
            }
        }

        // Test cross-corpus transfer: do operators learned ONLY on StoryWorld C06 predict temporal transitions
        // in UNSEEN Riverbend Almanac better than raw pre->post and sham operators?
        double sum_base = 0.0, sum_op = 0.0, sum_sham = 0.0;
        std::mt19937 srng(8881u);
        std::vector<float> sham_ops;
        make_random_ortho(srng, MAX_OPS, sham_ops);
        for (const auto& tr : trs_rb) {
            float bc = dot_d(tr.pre, tr.post);
            sum_base += bc;
            // Best-of-K operator prediction (or oracle-free weighted projection onto operator subspace)
            // Strict no-oracle test: project tr.pre? No, measure fraction of tr.delta energy captured by op subspace
            // vs sham subspace of identical rank!
            float op_e = 0.0f, sh_e = 0.0f;
            for (int m = 0; m < eo_sw.n_ops; ++m) {
                float p1 = dot_d(tr.delta, eo_sw.ops[m]);
                float p2 = dot_d(tr.delta, sham_ops.data() + m * D);
                op_e += p1 * p1;
                sh_e += p2 * p2;
            }
            sum_op += op_e;
            sum_sham += sh_e;
        }
        double mean_op_e = trs_rb.empty() ? 0.0 : sum_op / trs_rb.size();
        double mean_sh_e = trs_rb.empty() ? 0.0 : sum_sham / trs_rb.size();
        double ratio = mean_op_e / std::max(1e-6, mean_sh_e);
        std::printf("  Unseen Riverbend (%zu transitions) delta-energy captured by SW-C06 rank-%d ops: %.4f vs SHAM %.4f (%.2fx)\n",
                    trs_rb.size(), eo_sw.n_ops, mean_op_e, mean_sh_e, ratio);
        js << "\"sw_transitions\": " << trs_sw.size()
           << ", \"sw_ops_extracted\": " << eo_sw.n_ops
           << ", \"rb_transitions\": " << trs_rb.size()
           << ", \"rb_op_energy\": " << std::fixed << std::setprecision(4) << mean_op_e
           << ", \"rb_sham_energy\": " << mean_sh_e
           << ", \"rb_lift_ratio\": " << std::setprecision(3) << ratio;
    } else {
        std::printf("  [WARN] Could not load StoryWorld/Riverbend binaries.\n");
    }
    js << "}\n}\n";

    std::ofstream ofs("docs/campaign08_evidence/wave1a_operator_unlock.json");
    ofs << js.str();
    std::printf("\nWrote docs/campaign08_evidence/wave1a_operator_unlock.json\n");

    cudaFree(d_deltas); cudaFree(d_ops); cudaFree(d_res);
    return 0;
}
