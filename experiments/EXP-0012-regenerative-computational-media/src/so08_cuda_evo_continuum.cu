// EXP-0012 SO-08: CUDA Regenerative Computational Media (18-param RuleGenome)
// Targets RTX 4050 (sm_89, nvcc 13.5, --fmad=false, <=2.5GB VRAM).
// Supports --n-pa 4096 (CPU parity) and --n-pa 8192|16384 (zero-shot scale generalization).

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#define CUDA_CHECK(call)                                                     \
    do {                                                                     \
        cudaError_t err = (call);                                            \
        if (err != cudaSuccess) {                                            \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__,         \
                         __LINE__, cudaGetErrorString(err));                 \
            std::exit(1);                                                    \
        }                                                                    \
    } while (0)

#define CUDA_CHECK_KERNEL()                                                  \
    do {                                                                     \
        cudaError_t err = cudaGetLastError();                                \
        if (err != cudaSuccess) {                                            \
            std::fprintf(stderr, "CUDA kernel error %s:%d: %s\n", __FILE__,  \
                         __LINE__, cudaGetErrorString(err));                 \
            std::exit(1);                                                    \
        }                                                                    \
    } while (0)

namespace {

constexpr int D_MOD = 8; // 4 fast (0..3) + 4 slow (4..7)
constexpr int N_POOLS = 36;
constexpr int FEAT_DIM_DUMP = 96;
constexpr int CONT_PROJ_DIM = 512;
constexpr int BLOCK_SIZE = 256;

enum class Ensemble : int {
    CUE_X = 0,
    CTXA_CUE = 1,
    CTXB_CUE = 2,
    A1 = 3,
    B1 = 4,
    C1 = 5,
    C1_NEW = 6,
    A2 = 7,
    B2 = 8,
    C2 = 9,
    A3 = 10,
    B3 = 11,
    C3 = 12,
    ROUTINE_R = 13,
    COUNT = 14
};

inline int ens_start(Ensemble e, int ens_size) { return static_cast<int>(e) * ens_size; }
inline double clip_d(double x, double lo, double hi) { return x < lo ? lo : (x > hi ? hi : x); }

__device__ __forceinline__ float clip_f(float x, float lo, float hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

static std::string get_commit_sha() {
    std::string sha = "unknown";
    FILE* fp = popen("git rev-parse --short HEAD 2>/dev/null", "r");
    if (fp) {
        char buf[64];
        if (fgets(buf, sizeof(buf), fp)) {
            sha = buf;
            while (!sha.empty() && (sha.back() == '\n' || sha.back() == '\r')) sha.pop_back();
        }
        pclose(fp);
    }
    return sha;
}

// ============================================================================
// 18-Parameter Shared RuleGenome
// ============================================================================

struct RuleGenome {
    double alpha_efast   = 0.16;
    double alpha_eslow   = 0.030;
    double alpha_m_fast  = 0.28;
    double alpha_m_slow  = 0.065;
    double m_slow_self   = 0.96;
    double mod_gain_scale= 1.25;
    double eta_p_ctx     = 0.009;
    double eta_r_adapt   = 0.032;
    double eta_hebb      = 0.070;
    double eta_oja       = 1.15;
    double eta_mod_fast  = 0.85;
    double eta_mod_slow  = 0.70;
    double eta_reconsol  = 0.95;
    double pe_reconsol_th= 0.022;
    double homeo_rate    = 0.025;
    double comp_leak     = 0.16;
    double poolg_hab     = 0.015;
    double speak_margin  = 0.032;

    void clamp() {
        alpha_efast    = clip_d(alpha_efast,    0.01,  0.60);
        alpha_eslow    = clip_d(alpha_eslow,    0.002, 0.20);
        alpha_m_fast   = clip_d(alpha_m_fast,   0.05,  0.75);
        alpha_m_slow   = clip_d(alpha_m_slow,   0.005, 0.30);
        m_slow_self    = clip_d(m_slow_self,    0.00,  1.35);
        mod_gain_scale = clip_d(mod_gain_scale, 0.10,  3.00);
        eta_p_ctx      = clip_d(eta_p_ctx,      0.00,  0.06);
        eta_r_adapt    = clip_d(eta_r_adapt,    0.00,  0.12);
        eta_hebb       = clip_d(eta_hebb,       0.005, 0.25);
        eta_oja        = clip_d(eta_oja,        0.10,  3.00);
        eta_mod_fast   = clip_d(eta_mod_fast,   0.00,  4.00);
        eta_mod_slow   = clip_d(eta_mod_slow,   0.00,  4.00);
        eta_reconsol   = clip_d(eta_reconsol,   0.00,  3.00);
        pe_reconsol_th = clip_d(pe_reconsol_th, 0.005, 0.20);
        homeo_rate     = clip_d(homeo_rate,     0.001, 0.15);
        comp_leak      = clip_d(comp_leak,      0.00,  0.60);
        poolg_hab      = clip_d(poolg_hab,      0.001, 0.08);
        speak_margin   = clip_d(speak_margin,   0.005, 0.15);
    }

    static RuleGenome from_preset(const std::string& name) {
        RuleGenome g;
        if (name == "hand_default") {
            // defaults already set
        } else if (name == "compmod_fixed") {
            g.mod_gain_scale = 1.40;
            g.eta_p_ctx = 0.0;
            g.eta_r_adapt = 0.0;
            g.eta_reconsol = 0.0;
            g.comp_leak = 0.15;
            g.m_slow_self = 0.0;
        } else if (name.rfind("random_seed_", 0) == 0) {
            uint64_t seed = std::stoull(name.substr(12));
            std::mt19937_64 rng(seed);
            auto uni = [&](double lo, double hi) {
                return std::uniform_real_distribution<double>(lo, hi)(rng);
            };
            g.alpha_efast    = uni(0.04, 0.40);
            g.alpha_eslow    = uni(0.005, 0.10);
            g.alpha_m_fast   = uni(0.10, 0.55);
            g.alpha_m_slow   = uni(0.01, 0.18);
            g.m_slow_self    = uni(0.20, 1.25);
            g.mod_gain_scale = uni(0.40, 2.20);
            g.eta_p_ctx      = uni(0.001, 0.03);
            g.eta_r_adapt    = uni(0.005, 0.08);
            g.eta_hebb       = uni(0.02, 0.16);
            g.eta_oja        = uni(0.40, 2.20);
            g.eta_mod_fast   = uni(0.10, 2.50);
            g.eta_mod_slow   = uni(0.10, 2.50);
            g.eta_reconsol   = uni(0.10, 2.20);
            g.pe_reconsol_th = uni(0.008, 0.08);
            g.homeo_rate     = uni(0.005, 0.08);
            g.comp_leak      = uni(0.02, 0.40);
            g.poolg_hab      = uni(0.003, 0.05);
            g.speak_margin   = uni(0.012, 0.08);
        }
        g.clamp();
        return g;
    }

    std::string to_json() const {
        std::ostringstream os;
        os << std::fixed << std::setprecision(6);
        os << "{"
           << "\"alpha_efast\": " << alpha_efast << ", "
           << "\"alpha_eslow\": " << alpha_eslow << ", "
           << "\"alpha_m_fast\": " << alpha_m_fast << ", "
           << "\"alpha_m_slow\": " << alpha_m_slow << ", "
           << "\"m_slow_self\": " << m_slow_self << ", "
           << "\"mod_gain_scale\": " << mod_gain_scale << ", "
           << "\"eta_p_ctx\": " << eta_p_ctx << ", "
           << "\"eta_r_adapt\": " << eta_r_adapt << ", "
           << "\"eta_hebb\": " << eta_hebb << ", "
           << "\"eta_oja\": " << eta_oja << ", "
           << "\"eta_mod_fast\": " << eta_mod_fast << ", "
           << "\"eta_mod_slow\": " << eta_mod_slow << ", "
           << "\"eta_reconsol\": " << eta_reconsol << ", "
           << "\"pe_reconsol_th\": " << pe_reconsol_th << ", "
           << "\"homeo_rate\": " << homeo_rate << ", "
           << "\"comp_leak\": " << comp_leak << ", "
           << "\"poolg_hab\": " << poolg_hab << ", "
           << "\"speak_margin\": " << speak_margin
           << "}";
        return os.str();
    }

    bool load_json(const std::string& path) {
        std::ifstream ifs(path);
        if (!ifs) return false;
        std::string txt((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        auto parse_key = [&](const char* key, double& dst) {
            std::string pat = std::string("\"") + key + "\"";
            size_t pos = txt.find(pat);
            if (pos == std::string::npos) return;
            pos = txt.find(':', pos + pat.size());
            if (pos == std::string::npos) return;
            char* endp = nullptr;
            double v = std::strtod(txt.c_str() + pos + 1, &endp);
            if (endp != txt.c_str() + pos + 1 && std::isfinite(v)) dst = v;
        };
        parse_key("alpha_efast", alpha_efast);
        parse_key("alpha_eslow", alpha_eslow);
        parse_key("alpha_m_fast", alpha_m_fast);
        parse_key("alpha_m_slow", alpha_m_slow);
        parse_key("m_slow_self", m_slow_self);
        parse_key("mod_gain_scale", mod_gain_scale);
        parse_key("eta_p_ctx", eta_p_ctx);
        parse_key("eta_r_adapt", eta_r_adapt);
        parse_key("eta_hebb", eta_hebb);
        parse_key("eta_oja", eta_oja);
        parse_key("eta_mod_fast", eta_mod_fast);
        parse_key("eta_mod_slow", eta_mod_slow);
        parse_key("eta_reconsol", eta_reconsol);
        parse_key("pe_reconsol_th", pe_reconsol_th);
        parse_key("homeo_rate", homeo_rate);
        parse_key("comp_leak", comp_leak);
        parse_key("poolg_hab", poolg_hab);
        parse_key("speak_margin", speak_margin);
        clamp();
        return true;
    }
};

struct RuleGenomeF {
    float alpha_efast;
    float alpha_eslow;
    float alpha_m_fast;
    float alpha_m_slow;
    float m_slow_self;
    float mod_gain_scale;
    float eta_p_ctx;
    float eta_r_adapt;
    float eta_hebb;
    float eta_oja;
    float eta_mod_fast;
    float eta_mod_slow;
    float eta_reconsol;
    float pe_reconsol_th;
    float homeo_rate;
    float comp_leak;
    float poolg_hab;
    float speak_margin;
};

inline RuleGenomeF to_float_genome(const RuleGenome& g) {
    return RuleGenomeF{
        static_cast<float>(g.alpha_efast),
        static_cast<float>(g.alpha_eslow),
        static_cast<float>(g.alpha_m_fast),
        static_cast<float>(g.alpha_m_slow),
        static_cast<float>(g.m_slow_self),
        static_cast<float>(g.mod_gain_scale),
        static_cast<float>(g.eta_p_ctx),
        static_cast<float>(g.eta_r_adapt),
        static_cast<float>(g.eta_hebb),
        static_cast<float>(g.eta_oja),
        static_cast<float>(g.eta_mod_fast),
        static_cast<float>(g.eta_mod_slow),
        static_cast<float>(g.eta_reconsol),
        static_cast<float>(g.pe_reconsol_th),
        static_cast<float>(g.homeo_rate),
        static_cast<float>(g.comp_leak),
        static_cast<float>(g.poolg_hab),
        static_cast<float>(g.speak_margin)
    };
}

// ============================================================================
// Multimodal Continuous Sensory Port Dataset (CLIP ZCA or Fallback)
// ============================================================================

struct ContSensoryDataset {
    bool loaded_from_cache = false;
    int n_total = 0;
    int dim = CONT_PROJ_DIM;
    std::vector<float> vecs;
    std::vector<int32_t> role_ids;
    std::vector<uint8_t> is_train;
    float* d_vecs = nullptr;

    ~ContSensoryDataset() {
        if (d_vecs) {
            cudaFree(d_vecs);
            d_vecs = nullptr;
        }
    }

    static bool read_zca_bin(const std::string& path, int32_t& out_n, int32_t& out_d,
                             std::vector<float>& vec, std::vector<int32_t>& lbl, std::vector<uint8_t>& tr) {
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) return false;
        ifs.read(reinterpret_cast<char*>(&out_n), sizeof(int32_t));
        ifs.read(reinterpret_cast<char*>(&out_d), sizeof(int32_t));
        if (!ifs || out_n <= 0 || out_d <= 0) return false;
        vec.resize(static_cast<size_t>(out_n) * out_d);
        lbl.resize(out_n);
        tr.resize(out_n);
        ifs.read(reinterpret_cast<char*>(vec.data()), vec.size() * sizeof(float));
        ifs.read(reinterpret_cast<char*>(lbl.data()), lbl.size() * sizeof(int32_t));
        ifs.read(reinterpret_cast<char*>(tr.data()), tr.size() * sizeof(uint8_t));
        return static_cast<bool>(ifs);
    }

    void load_or_fallback(const std::string& clip_bin_path) {
        std::string vpath = clip_bin_path;
        if (vpath.empty()) {
            const char* home = std::getenv("HOME");
            if (home) {
                vpath = std::string(home) + "/.cache/synaptic-continuum/SO07/multimodal_cache/vision_clip_zca.bin";
            }
        }
        int32_t n = 0, d = 0;
        std::vector<float> raw;
        if (!vpath.empty() && read_zca_bin(vpath, n, d, raw, role_ids, is_train) && d == CONT_PROJ_DIM) {
            n_total = n;
            dim = d;
            vecs = std::move(raw);
            for (int i = 0; i < n_total; ++i) {
                double norm2 = 1e-12;
                for (int j = 0; j < dim; ++j) norm2 += vecs[i * dim + j] * vecs[i * dim + j];
                float inv = static_cast<float>(1.0 / std::sqrt(norm2));
                for (int j = 0; j < dim; ++j) vecs[i * dim + j] *= inv;
            }
            loaded_from_cache = true;
        } else {
            loaded_from_cache = false;
            n_total = 270;
            dim = CONT_PROJ_DIM;
            vecs.assign(n_total * dim, 0.0f);
            role_ids.resize(n_total);
            is_train.resize(n_total);
            std::mt19937_64 rng(0x5008C11FULL);
            std::normal_distribution<double> n01(0.0, 1.0);
            std::vector<double> protos(9 * dim, 0.0);
            for (int r = 0; r < 9; ++r) {
                for (int j = 0; j < dim; ++j) protos[r * dim + j] = n01(rng);
            }
            for (int i = 0; i < n_total; ++i) {
                int r = i % 9;
                role_ids[i] = r;
                is_train[i] = (i < 162) ? 1 : 0;
                double norm2 = 1e-12;
                for (int j = 0; j < dim; ++j) {
                    double v = 0.78 * protos[r * dim + j] + 0.35 * n01(rng);
                    vecs[i * dim + j] = static_cast<float>(v);
                    norm2 += v * v;
                }
                float inv = static_cast<float>(1.0 / std::sqrt(norm2));
                for (int j = 0; j < dim; ++j) vecs[i * dim + j] *= inv;
            }
        }
        if (d_vecs) CUDA_CHECK(cudaFree(d_vecs));
        CUDA_CHECK(cudaMalloc(&d_vecs, vecs.size() * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_vecs, vecs.data(), vecs.size() * sizeof(float), cudaMemcpyHostToDevice));
    }
};

// ============================================================================
// Pool_G: Real Autonomous Silence / Replay / Explore Gating
// ============================================================================

struct PoolG {
    std::array<double, 3> act{0.15, 0.05, 0.25};
    double hab = 0.0;
    int last_choice = 2;
    bool lesioned = false;

    int step(double pe, double lp, double e_slow_mean, bool sens_active, double poolg_hab_rate, std::mt19937_64& rng) {
        if (lesioned) {
            act = {0.50, 0.0, 0.0};
            last_choice = 0;
            return 0;
        }
        double noise0 = std::normal_distribution<double>(0.0, 0.015)(rng);
        double noise1 = std::normal_distribution<double>(0.0, 0.015)(rng);
        double noise2 = std::normal_distribution<double>(0.0, 0.015)(rng);

        if (sens_active && lp < 0.05) {
            hab = clip_d(hab + poolg_hab_rate * (0.4 + pe * 8.0), 0.0, 1.0);
        } else if (!sens_active) {
            hab = clip_d(hab - 0.5 * poolg_hab_rate, 0.0, 1.0);
        }

        double d_explore = (sens_active ? 0.45 : 0.05) + 2.2 * pe + 0.8 * std::max(0.0, lp) - 0.55 * hab + noise0;
        double d_replay  = (sens_active ? 0.06 : 0.48) + 1.15 * clip_d(e_slow_mean * 120.0, 0.0, 1.0) + 0.35 * std::max(0.0, -lp) - 0.40 * hab + noise1;
        double d_rest    = 0.30 + 0.55 * hab - (sens_active ? 0.38 : 0.0) - 1.4 * pe - 0.9 * clip_d(e_slow_mean * 120.0, 0.0, 1.0) + noise2;

        std::array<double, 3> drv{d_explore, d_replay, d_rest};
        double sum_a = act[0] + act[1] + act[2];
        for (int p = 0; p < 3; ++p) {
            double lat = 0.45 * (sum_a - act[p]);
            double self_e = 0.35 * act[p];
            act[p] = clip_d(0.65 * act[p] + 0.35 * std::tanh(std::max(0.0, drv[p] + self_e - lat)), 0.0, 1.0);
        }
        int best = 0;
        if (act[1] > act[best]) best = 1;
        if (act[2] > act[best]) best = 2;
        last_choice = best;
        return best;
    }
};

enum class ArmType {
    INTACT = 0,
    NO_IDLE = 1,
    SCALAR_MOD = 2,
    SHUFFLED_HIST = 3,
    POOLG_LESION = 4
};

// ============================================================================
// Device Scalars & CUDA Kernels
// ============================================================================

struct DeviceScalars {
    float e_slow_sum;
    int sens_active_cnt;
    float mean_dot_g;
    float total_act_prev;
    float sum_g_raw;
    float sum_g_scalar;
    float pe_sum;
    float coh_num;
    float coh_den;
    float novelty_sum;
    int finite_flag;
    float y_proj[D_MOD];
    float p_ctx_norm2[D_MOD];
};

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

__device__ __forceinline__ int warp_reduce_sum_int(int val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

__device__ __forceinline__ float block_reduce_sum(float val, float* smem) {
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    val = warp_reduce_sum(val);
    if (lane == 0) smem[wid] = val;
    __syncthreads();
    val = (threadIdx.x < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
    if (wid == 0) val = warp_reduce_sum(val);
    __syncthreads();
    return val;
}

__device__ __forceinline__ int block_reduce_sum_int(int val, int* smem) {
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    val = warp_reduce_sum_int(val);
    if (lane == 0) smem[wid] = val;
    __syncthreads();
    val = (threadIdx.x < (blockDim.x >> 5)) ? smem[lane] : 0;
    if (wid == 0) val = warp_reduce_sum_int(val);
    __syncthreads();
    return val;
}

__device__ __forceinline__ float device_endo_normal(uint64_t root, uint64_t step_count, int idx, float stddev) {
    uint64_t s1 = root ^ (step_count * 0x9e3779b97f4a7c15ULL + static_cast<uint64_t>(idx) * 0xbf58476d1ce4e5b9ULL);
    auto next_u = [](uint64_t z) -> uint64_t {
        z += 0x9e3779b97f4a7c15ULL;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    };
    uint64_t r1 = next_u(s1);
    uint64_t r2 = next_u(r1);
    float u1 = fmaxf(1e-7f, static_cast<float>((r1 >> 40) * (1.0 / 16777216.0)));
    float u2 = static_cast<float>((r2 >> 40) * (1.0 / 16777216.0));
    float z = sqrtf(-2.0f * logf(u1)) * cosf(6.28318530718f * u2);
    return z * stddev;
}

__global__ void k_clear_ext_drive(float* ext_drive, int n_pa) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_pa) ext_drive[i] = 0.0f;
}

__global__ void k_set_ens_drive(float* ext_drive, int n_pa, int s1, float v1, int s2, float v2, int ens_size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_pa) return;
    float v = 0.0f;
    if (s1 >= 0 && i >= s1 && i < s1 + ens_size) v = v1;
    if (s2 >= 0 && i >= s2 && i < s2 + ens_size) v = v2;
    ext_drive[i] = v;
}

__global__ void k_build_homotopy_drive(float* ext_drive, int n_pa,
                                       const int32_t* __restrict__ sens_idx,
                                       const float* __restrict__ sens_w,
                                       const float* __restrict__ ds_vec,
                                       int fallback_start, int ens_size, float alpha) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_pa) return;
    float v = 0.0f;
    if (alpha < 1.0f - 1e-6f && fallback_start >= 0 && i >= fallback_start && i < fallback_start + ens_size) {
        v = 0.90f * (1.0f - alpha);
    }
    if (alpha > 1e-6f && ds_vec != nullptr) {
        float dot = 0.0f;
        const int base = i * 8;
        for (int j = 0; j < 8; ++j) {
            dot += sens_w[base + j] * ds_vec[sens_idx[base + j]];
        }
        if (dot > 0.0f) {
            v += alpha * clip_f(dot * 2.2f, 0.0f, 0.95f);
        }
    }
    ext_drive[i] = v;
}

__global__ void k_reduce_pre(int n_pa, int n_edges,
                             const float* __restrict__ ext_drive,
                             const float* __restrict__ a_prev,
                             const float* __restrict__ r_gain,
                             const float* __restrict__ r_plast,
                             const float* __restrict__ m_eff,
                             const float* __restrict__ edge_e_slow,
                             float* __restrict__ dot_g,
                             float* __restrict__ dot_p,
                             DeviceScalars* __restrict__ sc) {
    __shared__ float smem_f[8];
    __shared__ int smem_i[8];

    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int sens_flag = 0;
    float act_p = 0.0f;
    float dg = 0.0f;

    if (i < n_pa) {
        if (ext_drive[i] > 1e-6f) sens_flag = 1;
        act_p = a_prev[i];
        float dp = 0.0f;
        const int base = i * D_MOD;
        for (int d = 0; d < D_MOD; ++d) {
            float me = m_eff[d];
            dg += r_gain[base + d] * me;
            dp += r_plast[base + d] * me;
        }
        dot_g[i] = dg;
        dot_p[i] = dp;
    }

    int sum_sens = block_reduce_sum_int(sens_flag, smem_i);
    float sum_act = block_reduce_sum(act_p, smem_f);
    float sum_dg = block_reduce_sum(dg, smem_f);

    float es_acc = 0.0f;
    int e_idx = i * 16;
    if (e_idx < n_edges) {
        es_acc = edge_e_slow[e_idx];
    }
    float sum_es = block_reduce_sum(es_acc, smem_f);

    if (threadIdx.x == 0) {
        if (sum_sens > 0) atomicAdd(&sc->sens_active_cnt, sum_sens);
        if (sum_act != 0.0f) atomicAdd(&sc->total_act_prev, sum_act);
        if (sum_dg != 0.0f) atomicAdd(&sc->mean_dot_g, sum_dg);
        if (sum_es != 0.0f) atomicAdd(&sc->e_slow_sum, sum_es);
    }
}

__global__ void k_reduce_edges_tail(int n_pa, int n_edges,
                                    const float* __restrict__ edge_e_slow,
                                    DeviceScalars* __restrict__ sc) {
    __shared__ float smem_f[8];
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int e_idx = (tid + n_pa) * 16;
    float val = (e_idx < n_edges) ? edge_e_slow[e_idx] : 0.0f;
    float sum_es = block_reduce_sum(val, smem_f);
    if (threadIdx.x == 0 && sum_es != 0.0f) {
        atomicAdd(&sc->e_slow_sum, sum_es);
    }
}

__global__ void k_compute_gain(int n_pa, float mod_gain_scale, float mean_dot_g,
                               const float* __restrict__ h,
                               const float* __restrict__ dot_g,
                               float* __restrict__ g_vec,
                               DeviceScalars* __restrict__ sc) {
    __shared__ float smem_f[8];
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float gs = 0.0f, gr = 0.0f;
    if (i < n_pa) {
        float hi = h[i];
        gs = clip_f(expf(hi), 0.35f, 2.2f);
        gr = clip_f(expf(hi + mod_gain_scale * (dot_g[i] - mean_dot_g)), 0.35f, 2.4f);
        g_vec[i] = gr;
    }
    float s_raw = block_reduce_sum(gr, smem_f);
    float s_sca = block_reduce_sum(gs, smem_f);
    if (threadIdx.x == 0) {
        atomicAdd(&sc->sum_g_raw, s_raw);
        atomicAdd(&sc->sum_g_scalar, s_sca);
    }
}

__global__ void k_recurrent_drive(int n_pa, int k_rec, bool sens_active, int pg_choice,
                                  float endo_scale, float global_inh,
                                  uint64_t root, uint64_t step_count,
                                  const int32_t* __restrict__ edge_pre,
                                  const float* __restrict__ edge_w_fast,
                                  const float* __restrict__ edge_w_cons,
                                  const float* __restrict__ a_prev,
                                  const float* __restrict__ ext_drive,
                                  const float* __restrict__ g_vec,
                                  const float* __restrict__ h,
                                  const float* __restrict__ fatigue,
                                  const DeviceScalars* __restrict__ sc,
                                  float* __restrict__ pred,
                                  float* __restrict__ reb,
                                  float* __restrict__ raw_in) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_pa) return;

    float g_norm_ratio = sc->sum_g_scalar / fmaxf(1e-8f, sc->sum_g_raw);
    float rec = 0.0f;
    float local_act = 0.0f;
    for (int k = 0; k < k_rec; ++k) {
        int e_idx = k * n_pa + i;
        int pre = edge_pre[e_idx];
        float ap = a_prev[pre];
        rec += (edge_w_fast[e_idx] + edge_w_cons[e_idx]) * ap;
        local_act += ap;
    }
    local_act /= static_cast<float>(k_rec);
    pred[i] = clip_f(rec, 0.0f, 1.0f);

    float ext = ext_drive[i];
    float g_i = clip_f(g_vec[i] * g_norm_ratio, 0.35f, 2.4f);
    float hi = h[i];
    float reb_i = (!sens_active && hi > 0.65f) ? clip_f(0.32f * endo_scale * (hi - 0.65f), 0.0f, 0.22f) : 0.0f;
    reb[i] = reb_i;

    float endo_jitter = 0.0f;
    if (!sens_active && pg_choice == 1) {
        endo_jitter = fmaxf(0.0f, device_endo_normal(root, step_count, i, 0.025f * endo_scale));
    }

    float exc = g_i * (1.02f * rec + ext) + reb_i + endo_jitter - 0.45f * fatigue[i];
    float drive = (exc - global_inh) / (1.0f + 1.15f * local_act);
    raw_in[i] = clip_f(0.20f * a_prev[i] + 0.80f * tanhf(fmaxf(0.0f, drive - 0.155f)), 0.0f, 1.0f);
}

__global__ void k_homeo_and_stats(int n_pa, RuleGenomeF th,
                                    const float* __restrict__ a,
                                    const float* __restrict__ pred,
                                    const float* __restrict__ ext_drive,
                                    const float* __restrict__ p_ctx,
                                    float* __restrict__ a_bar,
                                    float* __restrict__ a_fast,
                                    float* __restrict__ fatigue,
                                    float* __restrict__ h,
                                    float* __restrict__ x_ext_ema,
                                    DeviceScalars* __restrict__ sc) {
    __shared__ float smem[8];
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    float nov = 0.0f, pe_v = 0.0f, cn = 0.0f, cd = 0.0f;
    float dev = 0.0f;

    if (i < n_pa) {
        float ai = a[i];
        float ab = 0.98f * a_bar[i] + 0.02f * ai;
        float af = 0.70f * a_fast[i] + 0.30f * ai;
        a_bar[i] = ab;
        a_fast[i] = af;
        dev = ai - ab;

        float fat = fatigue[i];
        if (ai > 0.70f) {
            fat = clip_f(fat + 0.12f * (ai - 0.70f), 0.0f, 0.7f);
        } else {
            fat *= 0.88f;
        }
        fatigue[i] = fat;

        float hi = h[i];
        float dh = 0.0f;
        if (ab < 0.0015f) dh = th.homeo_rate * 3.0f * (0.0015f - ab) * 200.0f;
        else if (ab > 0.18f) dh = -th.homeo_rate * (ab - 0.18f) * 5.0f;
        else dh = -0.5f * th.homeo_rate * hi;
        h[i] = clip_f(hi + dh, -1.5f, 1.5f);

        float ext = ext_drive[i];
        float xema = x_ext_ema[i];
        nov = fabsf(ext - xema);
        x_ext_ema[i] = 0.85f * xema + 0.15f * ext;

        pe_v = fabsf(ai - pred[i]);
        cn = ai * af;
        cd = ai * ai;
    }

    float s_nov = block_reduce_sum(nov, smem);
    float s_pe = block_reduce_sum(pe_v, smem);
    float s_cn = block_reduce_sum(cn, smem);
    float s_cd = block_reduce_sum(cd, smem);
    if (threadIdx.x == 0) {
        atomicAdd(&sc->novelty_sum, s_nov);
        atomicAdd(&sc->pe_sum, s_pe);
        atomicAdd(&sc->coh_num, s_cn);
        atomicAdd(&sc->coh_den, s_cd);
    }

    for (int d = 0; d < D_MOD; ++d) {
        float y = (i < n_pa) ? (p_ctx[d * n_pa + i] * dev) : 0.0f;
        float sy = block_reduce_sum(y, smem);
        if (threadIdx.x == 0 && sy != 0.0f) {
            atomicAdd(&sc->y_proj[d], sy);
        }
    }
}

__global__ void k_update_p_ctx(int n_pa, float eta_p_ctx,
                               const float* __restrict__ a,
                               const float* __restrict__ a_bar,
                               const float* __restrict__ y_proj,
                               float* __restrict__ p_ctx,
                               DeviceScalars* __restrict__ sc) {
    __shared__ float smem[8];
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float xi = (i < n_pa) ? (a[i] - a_bar[i]) : 0.0f;
    bool active = (i < n_pa) && (fabsf(xi) >= 0.02f);

    if (active) {
        float recon = 0.0f;
        for (int d = 0; d < D_MOD; ++d) {
            float pd = p_ctx[d * n_pa + i];
            float yd = y_proj[d];
            recon += yd * pd;
            float dp = eta_p_ctx * yd * (xi - recon);
            p_ctx[d * n_pa + i] = clip_f(pd + dp, -0.5f, 0.5f);
        }
    }

    for (int d = 0; d < D_MOD; ++d) {
        float v = (i < n_pa) ? p_ctx[d * n_pa + i] : 0.0f;
        float sn2 = block_reduce_sum(v * v, smem);
        if (threadIdx.x == 0 && sn2 != 0.0f) {
            atomicAdd(&sc->p_ctx_norm2[d], sn2);
        }
    }
}

__global__ void k_norm_p_ctx(int n_pa, float* __restrict__ p_ctx, const DeviceScalars* __restrict__ sc) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_pa) return;
    for (int d = 0; d < D_MOD; ++d) {
        float n2 = sc->p_ctx_norm2[d] + 1e-8f;
        if (n2 > 1.2f || n2 < 0.8f) {
            p_ctx[d * n_pa + i] *= rsqrtf(n2);
        }
    }
}

__global__ void k_update_edges(int n_pa, int k_rec, RuleGenomeF th,
                               bool learn_weights, bool do_reconsol, bool scalar_mod, int pg_choice,
                               const float* __restrict__ a,
                               const float* __restrict__ a_prev,
                               const float* __restrict__ pred,
                               const float* __restrict__ dot_p,
                               const int32_t* __restrict__ edge_pre,
                               float* __restrict__ edge_w_fast,
                               float* __restrict__ edge_w_cons,
                               float* __restrict__ edge_e_fast,
                               float* __restrict__ edge_e_slow) {
    int post = blockIdx.x * blockDim.x + threadIdx.x;
    if (post >= n_pa) return;

    float a_post = a[post];
    float pred_post = pred[post];
    bool active_post = (a_post >= 0.02f || pred_post >= 0.04f);
    if (!active_post && !learn_weights) return;

    float mod_f = 1.0f;
    float mod_s = 1.0f;
    if (!scalar_mod) {
        float dp = dot_p[post];
        mod_f = clip_f(expf(th.eta_mod_fast * dp), 0.05f, 3.2f);
        mod_s = clip_f(expf(th.eta_mod_slow * dp), 0.05f, 3.2f);
    }
    float eta_i = th.eta_hebb * mod_f;
    bool mismatch_post = do_reconsol && (pred_post > a_post + 0.05f);
    float cons_rate = 0.012f * mod_s * ((pg_choice == 1) ? 3.0f : 1.0f);

    for (int k = 0; k < k_rec; ++k) {
        int e_idx = k * n_pa + post;
        float pre_act = a_prev[edge_pre[e_idx]];
        float coact = pre_act * a_post;

        float ef = (1.0f - th.alpha_efast) * edge_e_fast[e_idx] + th.alpha_efast * coact;
        float es = (1.0f - th.alpha_eslow) * edge_e_slow[e_idx] + th.alpha_eslow * coact;
        edge_e_fast[e_idx] = ef;
        edge_e_slow[e_idx] = es;

        if (!learn_weights) continue;

        float wf = edge_w_fast[e_idx];
        float wc = edge_w_cons[e_idx];

        if (pre_act >= 0.02f && a_post >= 0.02f) {
            float err_term = (a_post - 0.65f * pred_post);
            float dw = eta_i * (err_term * pre_act - th.eta_oja * a_post * a_post * wf);
            wf = clip_f(wf + dw, 0.0f, 0.055f);
        }

        if (pg_choice == 1 || es > 0.012f) {
            float target_c = fminf(0.055f, fmaxf(wf * 1.15f, es * 0.25f));
            if (target_c > wc) {
                wc = clip_f(wc + cons_rate * (target_c - wc), 0.0f, 0.055f);
            }
        }

        if (mismatch_post && (ef > 0.025f || es > 0.015f)) {
            float elig = fmaxf(ef, es);
            float unlearn = th.eta_reconsol * (pred_post - a_post) * elig;
            wf = clip_f(wf - unlearn, 0.0f, 0.055f);
            wc = clip_f(wc - 0.85f * unlearn, 0.0f, 0.055f);
        }

        edge_w_fast[e_idx] = wf;
        edge_w_cons[e_idx] = wc;
    }
}

__global__ void k_update_receptors(int n_pa, float eta_r_adapt,
                                   const float* __restrict__ a,
                                   const float* __restrict__ a_bar,
                                   const float* __restrict__ m_eff,
                                   float* __restrict__ r_gain,
                                   float* __restrict__ r_plast) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_pa) return;
    float dev = a[i] - a_bar[i];
    if (fabsf(dev) < 0.03f) return;
    const int base = i * D_MOD;
    for (int d = 0; d < D_MOD; ++d) {
        float me = m_eff[d];
        float rg = r_gain[base + d];
        float rp = r_plast[base + d];
        r_gain[base + d]  = clip_f(rg + eta_r_adapt * dev * me - 0.0008f * rg, -1.8f, 1.8f);
        r_plast[base + d] = clip_f(rp + eta_r_adapt * dev * me - 0.0008f * rp, -2.0f, 2.0f);
    }
}

__global__ void k_check_finite(int n_pa,
                               const float* __restrict__ a,
                               const float* __restrict__ h,
                               const float* __restrict__ fatigue,
                               DeviceScalars* __restrict__ sc) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_pa) return;
    if (!isfinite(a[i]) || !isfinite(h[i]) || !isfinite(fatigue[i])) {
        atomicExch(&sc->finite_flag, 0);
    }
}

// ============================================================================
// GPU Medium Container (RAII, SoA layout on device)
// ============================================================================

struct GpuMedium {
    int n_pa = 4096;
    int k_rec = 48;
    int ens_size = 48;
    int k_wta = 256;

    uint64_t root = 18001;
    RuleGenome theta;
    ArmType arm = ArmType::INTACT;

    std::mt19937_64 rng;
    std::mt19937_64 shuffle_rng;

    // Host mirrors for fast k-WTA & O(1) readout
    std::vector<float> h_a;
    std::vector<float> h_a_prev;

    std::vector<double> m;
    std::vector<double> m_prev;
    std::vector<double> m_ctxA_snap;
    std::vector<double> m_ctxB_snap;

    PoolG poolg;
    double pe_fast = 0.0;
    double pe_slow = 0.0;
    double last_pe = 0.0;
    double last_lp = 0.0;
    double last_coh = 0.0;

    bool m_frozen = false;
    bool finite_audit = true;
    uint64_t step_count = 0;
    uint64_t sensory_writes = 0;
    uint64_t silent_plast_ticks = 0;

    uint64_t poolg_ticks = 0;
    uint64_t poolg_rest_cnt = 0;
    uint64_t poolg_replay_cnt = 0;
    uint64_t poolg_switch_cnt = 0;
    int prev_poolg_choice = -1;

    // Device buffers
    bool allocated = false;
    float *d_a = nullptr, *d_a_prev = nullptr, *d_a_bar = nullptr, *d_a_fast = nullptr;
    float *d_pred = nullptr, *d_h = nullptr, *d_reb = nullptr, *d_fatigue = nullptr, *d_x_ext_ema = nullptr;
    float *d_ext_drive = nullptr, *d_dot_g = nullptr, *d_dot_p = nullptr, *d_g_vec = nullptr, *d_raw_in = nullptr;
    float *d_r_gain = nullptr, *d_r_plast = nullptr, *d_p_ctx = nullptr;
    float *d_m_eff = nullptr;

    int32_t* d_edge_pre = nullptr;
    float *d_edge_w_fast = nullptr, *d_edge_w_cons = nullptr, *d_edge_e_fast = nullptr, *d_edge_e_slow = nullptr;

    int32_t* d_sens_idx = nullptr;
    float* d_sens_w = nullptr;

    DeviceScalars* d_scalars = nullptr;

    GpuMedium() = default;
    ~GpuMedium() { free_device(); }
    GpuMedium(const GpuMedium&) = delete;
    GpuMedium& operator=(const GpuMedium&) = delete;

    void alloc_device(int n, int k) {
        if (allocated && n_pa == n && k_rec == k) return;
        free_device();
        n_pa = n;
        k_rec = k;
        int scale = std::max(1, n_pa / 4096);
        ens_size = 48 * scale;
        k_wta = 256 * scale;

        size_t nb = static_cast<size_t>(n_pa) * sizeof(float);
        size_t ndb = static_cast<size_t>(n_pa) * D_MOD * sizeof(float);
        size_t eb_f = static_cast<size_t>(n_pa) * k_rec * sizeof(float);
        size_t eb_i = static_cast<size_t>(n_pa) * k_rec * sizeof(int32_t);
        size_t sb_f = static_cast<size_t>(n_pa) * 8 * sizeof(float);
        size_t sb_i = static_cast<size_t>(n_pa) * 8 * sizeof(int32_t);

        CUDA_CHECK(cudaMalloc(&d_a, nb));
        CUDA_CHECK(cudaMalloc(&d_a_prev, nb));
        CUDA_CHECK(cudaMalloc(&d_a_bar, nb));
        CUDA_CHECK(cudaMalloc(&d_a_fast, nb));
        CUDA_CHECK(cudaMalloc(&d_pred, nb));
        CUDA_CHECK(cudaMalloc(&d_h, nb));
        CUDA_CHECK(cudaMalloc(&d_reb, nb));
        CUDA_CHECK(cudaMalloc(&d_fatigue, nb));
        CUDA_CHECK(cudaMalloc(&d_x_ext_ema, nb));
        CUDA_CHECK(cudaMalloc(&d_ext_drive, nb));
        CUDA_CHECK(cudaMalloc(&d_dot_g, nb));
        CUDA_CHECK(cudaMalloc(&d_dot_p, nb));
        CUDA_CHECK(cudaMalloc(&d_g_vec, nb));
        CUDA_CHECK(cudaMalloc(&d_raw_in, nb));

        CUDA_CHECK(cudaMalloc(&d_r_gain, ndb));
        CUDA_CHECK(cudaMalloc(&d_r_plast, ndb));
        CUDA_CHECK(cudaMalloc(&d_p_ctx, ndb));
        CUDA_CHECK(cudaMalloc(&d_m_eff, D_MOD * sizeof(float)));

        CUDA_CHECK(cudaMalloc(&d_edge_pre, eb_i));
        CUDA_CHECK(cudaMalloc(&d_edge_w_fast, eb_f));
        CUDA_CHECK(cudaMalloc(&d_edge_w_cons, eb_f));
        CUDA_CHECK(cudaMalloc(&d_edge_e_fast, eb_f));
        CUDA_CHECK(cudaMalloc(&d_edge_e_slow, eb_f));

        CUDA_CHECK(cudaMalloc(&d_sens_idx, sb_i));
        CUDA_CHECK(cudaMalloc(&d_sens_w, sb_f));

        CUDA_CHECK(cudaMalloc(&d_scalars, sizeof(DeviceScalars)));
        allocated = true;
    }

    void free_device() {
        if (!allocated) return;
        cudaFree(d_a); cudaFree(d_a_prev); cudaFree(d_a_bar); cudaFree(d_a_fast);
        cudaFree(d_pred); cudaFree(d_h); cudaFree(d_reb); cudaFree(d_fatigue); cudaFree(d_x_ext_ema);
        cudaFree(d_ext_drive); cudaFree(d_dot_g); cudaFree(d_dot_p); cudaFree(d_g_vec); cudaFree(d_raw_in);
        cudaFree(d_r_gain); cudaFree(d_r_plast); cudaFree(d_p_ctx); cudaFree(d_m_eff);
        cudaFree(d_edge_pre); cudaFree(d_edge_w_fast); cudaFree(d_edge_w_cons); cudaFree(d_edge_e_fast); cudaFree(d_edge_e_slow);
        cudaFree(d_sens_idx); cudaFree(d_sens_w);
        cudaFree(d_scalars);
        allocated = false;
    }

    void copy_from(const GpuMedium& src) {
        alloc_device(src.n_pa, src.k_rec);
        root = src.root;
        theta = src.theta;
        arm = src.arm;
        rng = src.rng;
        shuffle_rng = src.shuffle_rng;
        h_a = src.h_a;
        h_a_prev = src.h_a_prev;
        m = src.m;
        m_prev = src.m_prev;
        m_ctxA_snap = src.m_ctxA_snap;
        m_ctxB_snap = src.m_ctxB_snap;
        poolg = src.poolg;
        pe_fast = src.pe_fast;
        pe_slow = src.pe_slow;
        last_pe = src.last_pe;
        last_lp = src.last_lp;
        last_coh = src.last_coh;
        m_frozen = src.m_frozen;
        finite_audit = src.finite_audit;
        step_count = src.step_count;
        sensory_writes = src.sensory_writes;
        silent_plast_ticks = src.silent_plast_ticks;
        poolg_ticks = src.poolg_ticks;
        poolg_rest_cnt = src.poolg_rest_cnt;
        poolg_replay_cnt = src.poolg_replay_cnt;
        poolg_switch_cnt = src.poolg_switch_cnt;
        prev_poolg_choice = src.prev_poolg_choice;

        size_t nb = static_cast<size_t>(n_pa) * sizeof(float);
        size_t ndb = static_cast<size_t>(n_pa) * D_MOD * sizeof(float);
        size_t eb_f = static_cast<size_t>(n_pa) * k_rec * sizeof(float);
        size_t eb_i = static_cast<size_t>(n_pa) * k_rec * sizeof(int32_t);
        size_t sb_f = static_cast<size_t>(n_pa) * 8 * sizeof(float);
        size_t sb_i = static_cast<size_t>(n_pa) * 8 * sizeof(int32_t);

        CUDA_CHECK(cudaMemcpy(d_a, src.d_a, nb, cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_a_prev, src.d_a_prev, nb, cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_a_bar, src.d_a_bar, nb, cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_a_fast, src.d_a_fast, nb, cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_pred, src.d_pred, nb, cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_h, src.d_h, nb, cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_reb, src.d_reb, nb, cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_fatigue, src.d_fatigue, nb, cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_x_ext_ema, src.d_x_ext_ema, nb, cudaMemcpyDeviceToDevice));

        CUDA_CHECK(cudaMemcpy(d_r_gain, src.d_r_gain, ndb, cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_r_plast, src.d_r_plast, ndb, cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_p_ctx, src.d_p_ctx, ndb, cudaMemcpyDeviceToDevice));

        CUDA_CHECK(cudaMemcpy(d_edge_pre, src.d_edge_pre, eb_i, cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_edge_w_fast, src.d_edge_w_fast, eb_f, cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_edge_w_cons, src.d_edge_w_cons, eb_f, cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_edge_e_fast, src.d_edge_e_fast, eb_f, cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_edge_e_slow, src.d_edge_e_slow, eb_f, cudaMemcpyDeviceToDevice));

        CUDA_CHECK(cudaMemcpy(d_sens_idx, src.d_sens_idx, sb_i, cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_sens_w, src.d_sens_w, sb_f, cudaMemcpyDeviceToDevice));
    }

    void init(uint64_t seed, const RuleGenome& g, int n, int k) {
        alloc_device(n, k);
        root = seed;
        theta = g;
        theta.clamp();
        rng.seed(seed);
        shuffle_rng.seed(seed ^ 0x517cc1b727220a95ULL);

        h_a.assign(n_pa, 0.0f);
        h_a_prev.assign(n_pa, 0.0f);

        m.assign(D_MOD, 0.0);
        m_prev.assign(D_MOD, 0.0);
        m_ctxA_snap.assign(D_MOD, 0.0);
        m_ctxB_snap.assign(D_MOD, 0.0);

        poolg = PoolG{};
        pe_fast = pe_slow = last_pe = last_lp = last_coh = 0.0;
        m_frozen = false;
        finite_audit = true;
        step_count = sensory_writes = silent_plast_ticks = 0;
        poolg_ticks = poolg_rest_cnt = poolg_replay_cnt = poolg_switch_cnt = 0;
        prev_poolg_choice = -1;

        std::vector<float> zero_n(n_pa, 0.0f);
        std::vector<float> bar_n(n_pa, 0.04f);
        std::vector<float> r_gain(n_pa * D_MOD, 0.0f);
        std::vector<float> r_plast(n_pa * D_MOD, 0.0f);
        std::vector<float> p_ctx(D_MOD * n_pa, 0.0f);
        std::vector<int32_t> edge_pre(static_cast<size_t>(n_pa) * k_rec, 0);
        std::vector<float> edge_w_fast(static_cast<size_t>(n_pa) * k_rec, 0.0f);
        std::vector<float> edge_zero(static_cast<size_t>(n_pa) * k_rec, 0.0f);
        std::vector<int32_t> sens_idx(n_pa * 8, 0);
        std::vector<float> sens_w(n_pa * 8, 0.0f);

        std::normal_distribution<double> norm01(0.0, 1.0);
        std::uniform_real_distribution<double> uni01(0.0, 1.0);

        const int bg_start = 14 * ens_size;
        const int bg_mid = bg_start + (n_pa - bg_start) / 2;

        auto is_pool_a = [&](int i) {
            if (i >= ens_start(Ensemble::CTXA_CUE, ens_size) && i < ens_start(Ensemble::CTXB_CUE, ens_size)) return true;
            if (i >= ens_start(Ensemble::A1, ens_size) && i < ens_start(Ensemble::A2, ens_size)) return true;
            if (i >= bg_start && i < bg_mid) return true;
            return false;
        };
        auto is_pool_b = [&](int i) {
            if (i >= ens_start(Ensemble::CTXB_CUE, ens_size) && i < ens_start(Ensemble::A1, ens_size)) return true;
            if (i >= ens_start(Ensemble::A2, ens_size) && i < ens_start(Ensemble::ROUTINE_R, ens_size)) return true;
            if (i >= bg_mid) return true;
            return false;
        };

        for (int post = 0; post < n_pa; ++post) {
            bool pa = is_pool_a(post);
            bool pb = is_pool_b(post);
            for (int kk = 0; kk < k_rec; ++kk) {
                int pre = 0;
                if ((pa || pb) && uni01(rng) < 0.70) {
                    if (pa) {
                        if (uni01(rng) < 0.45) {
                            int r = static_cast<int>(uni01(rng) * (5 * ens_size));
                            pre = (r < ens_size)
                                      ? (ens_start(Ensemble::CTXA_CUE, ens_size) + r)
                                      : (ens_start(Ensemble::A1, ens_size) + (r - ens_size));
                        } else {
                            pre = bg_start + static_cast<int>(uni01(rng) * (bg_mid - bg_start));
                        }
                    } else {
                        if (uni01(rng) < 0.45) {
                            int r = static_cast<int>(uni01(rng) * (7 * ens_size));
                            pre = (r < ens_size)
                                      ? (ens_start(Ensemble::CTXB_CUE, ens_size) + r)
                                      : (ens_start(Ensemble::A2, ens_size) + (r - ens_size));
                        } else {
                            pre = bg_mid + static_cast<int>(uni01(rng) * (n_pa - bg_mid));
                        }
                    }
                    if (pre == post) pre = (post + 1) % n_pa;
                } else {
                    do {
                        pre = static_cast<int>(uni01(rng) * n_pa);
                    } while (pre == post);
                }
                if (kk < 10 && (pa || pb)) {
                    pre = ens_start(Ensemble::CUE_X, ens_size) + (post + kk) % ens_size;
                } else if (kk >= 10 && kk < 16 && (post >= ens_start(Ensemble::C1, ens_size) && post < ens_start(Ensemble::C1, ens_size) + ens_size)) {
                    pre = ens_start(Ensemble::A1, ens_size) + (post + kk) % ens_size;
                } else if (kk >= 10 && kk < 16 && (post >= ens_start(Ensemble::C2, ens_size) && post < ens_start(Ensemble::C2, ens_size) + ens_size)) {
                    pre = ens_start(Ensemble::A2, ens_size) + (post + kk) % ens_size;
                } else if (kk >= 10 && kk < 16 && (post >= ens_start(Ensemble::C3, ens_size) && post < ens_start(Ensemble::C3, ens_size) + ens_size)) {
                    pre = ens_start(Ensemble::A3, ens_size) + (post + kk) % ens_size;
                }
                size_t e_idx = static_cast<size_t>(kk) * n_pa + post;
                edge_pre[e_idx] = pre;
                edge_w_fast[e_idx] = static_cast<float>(0.004 * uni01(rng));
            }

            double norm_g = 0.0, norm_p = 0.0;
            double vg_tmp[D_MOD], vp_tmp[D_MOD];
            for (int d = 0; d < D_MOD; ++d) {
                double vg = norm01(rng);
                double vp = vg * 0.75 + norm01(rng) * 0.45;
                vg_tmp[d] = vg;
                vp_tmp[d] = vp;
                norm_g += vg * vg;
                norm_p += vp * vp;
            }
            norm_g = std::sqrt(norm_g + 1e-8);
            norm_p = std::sqrt(norm_p + 1e-8);
            for (int d = 0; d < D_MOD; ++d) {
                r_gain[post * D_MOD + d] = static_cast<float>(vg_tmp[d] * 0.85 / norm_g);
                r_plast[post * D_MOD + d] = static_cast<float>(vp_tmp[d] * 1.15 / norm_p);
            }

            double sn2 = 1e-8;
            double sw_tmp[8];
            for (int j = 0; j < 8; ++j) {
                sens_idx[post * 8 + j] = static_cast<int32_t>(uni01(rng) * CONT_PROJ_DIM) % CONT_PROJ_DIM;
                double sw = norm01(rng);
                sw_tmp[j] = sw;
                sn2 += sw * sw;
            }
            double sinv = 1.0 / std::sqrt(sn2);
            for (int j = 0; j < 8; ++j) sens_w[post * 8 + j] = static_cast<float>(sw_tmp[j] * sinv);
        }

        for (int d = 0; d < D_MOD; ++d) {
            double norm2 = 1e-8;
            std::vector<double> tmp_row(n_pa);
            for (int i = 0; i < n_pa; ++i) {
                double v = norm01(rng);
                tmp_row[i] = v;
                norm2 += v * v;
            }
            double inv = 1.0 / std::sqrt(norm2);
            for (int i = 0; i < n_pa; ++i) p_ctx[d * n_pa + i] = static_cast<float>(tmp_row[i] * inv);
        }

        size_t nb = static_cast<size_t>(n_pa) * sizeof(float);
        CUDA_CHECK(cudaMemcpy(d_a, zero_n.data(), nb, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_a_prev, zero_n.data(), nb, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_a_bar, bar_n.data(), nb, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_a_fast, zero_n.data(), nb, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pred, zero_n.data(), nb, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_h, zero_n.data(), nb, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_reb, zero_n.data(), nb, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_fatigue, zero_n.data(), nb, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_x_ext_ema, zero_n.data(), nb, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ext_drive, zero_n.data(), nb, cudaMemcpyHostToDevice));

        CUDA_CHECK(cudaMemcpy(d_r_gain, r_gain.data(), r_gain.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_r_plast, r_plast.data(), r_plast.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_p_ctx, p_ctx.data(), p_ctx.size() * sizeof(float), cudaMemcpyHostToDevice));

        CUDA_CHECK(cudaMemcpy(d_edge_pre, edge_pre.data(), edge_pre.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_edge_w_fast, edge_w_fast.data(), edge_w_fast.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_edge_w_cons, edge_zero.data(), edge_zero.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_edge_e_fast, edge_zero.data(), edge_zero.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_edge_e_slow, edge_zero.data(), edge_zero.size() * sizeof(float), cudaMemcpyHostToDevice));

        CUDA_CHECK(cudaMemcpy(d_sens_idx, sens_idx.data(), sens_idx.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_sens_w, sens_w.data(), sens_w.size() * sizeof(float), cudaMemcpyHostToDevice));
    }

    double ensemble_mean(Ensemble e) const {
        int s = ens_start(e, ens_size);
        double sum = 0.0;
        for (int i = s; i < s + ens_size; ++i) sum += h_a[i];
        return sum / ens_size;
    }

    double mean_activity() const {
        double sum = 0.0;
        for (int i = 0; i < n_pa; ++i) sum += h_a[i];
        return sum / n_pa;
    }

    std::array<double, FEAT_DIM_DUMP> extract_96d_features() const {
        std::array<double, FEAT_DIM_DUMP> f{};
        const int pool_sz = n_pa / N_POOLS;
        for (int p = 0; p < N_POOLS; ++p) {
            int s = p * pool_sz;
            int e = (p == N_POOLS - 1) ? n_pa : (s + pool_sz);
            double sa = 0.0, sap = 0.0;
            for (int i = s; i < e; ++i) {
                sa += h_a[i];
                sap += h_a_prev[i];
            }
            double inv = 1.0 / std::max(1, e - s);
            f[p] = sa * inv;
            f[48 + p] = (sa - sap) * inv;
        }
        for (int d = 0; d < 4; ++d) {
            f[36 + d] = m[d];
            f[40 + d] = m[4 + d];
        }
        f[44] = poolg.act[0];
        f[45] = poolg.act[1];
        f[46] = poolg.act[2];
        f[47] = poolg.hab;
        for (int d = 0; d < D_MOD; ++d) {
            f[84 + d] = m[d] - m_prev[d];
        }
        f[92] = pe_fast;
        f[93] = pe_slow;
        f[94] = last_coh;
        f[95] = last_lp;
        return f;
    }

    void set_empty_drive() {
        int grid = (n_pa + BLOCK_SIZE - 1) / BLOCK_SIZE;
        k_clear_ext_drive<<<grid, BLOCK_SIZE>>>(d_ext_drive, n_pa);
        CUDA_CHECK_KERNEL();
    }

    void set_ens_drive(Ensemble e1, float v1, int e2_idx = -1, float v2 = 0.0f) {
        int grid = (n_pa + BLOCK_SIZE - 1) / BLOCK_SIZE;
        int s1 = ens_start(e1, ens_size);
        int s2 = (e2_idx >= 0) ? e2_idx * ens_size : -1;
        k_set_ens_drive<<<grid, BLOCK_SIZE>>>(d_ext_drive, n_pa, s1, v1, s2, v2, ens_size);
        CUDA_CHECK_KERNEL();
    }

    void set_homotopy_drive(const ContSensoryDataset& ds, int sample_idx, Ensemble fallback_ens, double alpha) {
        int grid = (n_pa + BLOCK_SIZE - 1) / BLOCK_SIZE;
        int fb_start = (static_cast<int>(fallback_ens) >= 0) ? ens_start(fallback_ens, ens_size) : -1;
        const float* ds_vec = (ds.n_total > 0) ? (ds.d_vecs + (sample_idx % ds.n_total) * ds.dim) : nullptr;
        k_build_homotopy_drive<<<grid, BLOCK_SIZE>>>(d_ext_drive, n_pa, d_sens_idx, d_sens_w, ds_vec, fb_start, ens_size, static_cast<float>(alpha));
        CUDA_CHECK_KERNEL();
    }

    void step(bool learn_weights, bool learn_ctx, bool track_idle_writes = false, int clamp_mask_ens = -1) {
        h_a_prev = h_a;
        m_prev = m;
        step_count++;

        std::swap(d_a, d_a_prev);

        float m_eff_f[D_MOD];
        for (int d = 0; d < D_MOD; ++d) {
            m_eff_f[d] = (arm == ArmType::SCALAR_MOD) ? 0.0f : static_cast<float>(m[d]);
        }
        CUDA_CHECK(cudaMemcpy(d_m_eff, m_eff_f, D_MOD * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_scalars, 0, sizeof(DeviceScalars)));
        int fin_init = 1;
        CUDA_CHECK(cudaMemcpy(&d_scalars->finite_flag, &fin_init, sizeof(int), cudaMemcpyHostToDevice));

        int grid = (n_pa + BLOCK_SIZE - 1) / BLOCK_SIZE;
        int n_edges = n_pa * k_rec;

        k_reduce_pre<<<grid, BLOCK_SIZE>>>(n_pa, n_edges, d_ext_drive, d_a_prev, d_r_gain, d_r_plast, d_m_eff,
                                           d_edge_e_slow, d_dot_g, d_dot_p, d_scalars);
        CUDA_CHECK_KERNEL();

        int n_es_samples = (n_edges + 15) / 16;
        if (n_es_samples > n_pa) {
            int rem = n_es_samples - n_pa;
            int grid_tail = (rem + BLOCK_SIZE - 1) / BLOCK_SIZE;
            k_reduce_edges_tail<<<grid_tail, BLOCK_SIZE>>>(n_pa, n_edges, d_edge_e_slow, d_scalars);
            CUDA_CHECK_KERNEL();
        }

        DeviceScalars h_sc{};
        CUDA_CHECK(cudaMemcpy(&h_sc, d_scalars, sizeof(DeviceScalars), cudaMemcpyDeviceToHost));

        bool sens_active = (h_sc.sens_active_cnt > 0);
        if (track_idle_writes) sensory_writes += static_cast<uint64_t>(h_sc.sens_active_cnt);
        double e_slow_mean = static_cast<double>(h_sc.e_slow_sum) / static_cast<double>(std::max(1, n_edges / 16));

        poolg.lesioned = (arm == ArmType::POOLG_LESION);
        int pg_choice = poolg.step(last_pe, last_lp, e_slow_mean, sens_active, theta.poolg_hab, rng);
        poolg_ticks++;
        if (pg_choice == 2) poolg_rest_cnt++;
        if (pg_choice == 1) poolg_replay_cnt++;
        if (prev_poolg_choice >= 0 && prev_poolg_choice != pg_choice) poolg_switch_cnt++;
        prev_poolg_choice = pg_choice;

        float mean_dot_g = h_sc.mean_dot_g / static_cast<float>(n_pa);
        float mean_act_prev = h_sc.total_act_prev / static_cast<float>(n_pa);
        float global_inh = 2.0f * std::max(0.0f, mean_act_prev - 0.025f);
        float endo_scale = (pg_choice == 2) ? 0.10f : ((pg_choice == 1) ? 1.0f : 0.35f);

        k_compute_gain<<<grid, BLOCK_SIZE>>>(n_pa, static_cast<float>(theta.mod_gain_scale), mean_dot_g,
                                             d_h, d_dot_g, d_g_vec, d_scalars);
        CUDA_CHECK_KERNEL();

        k_recurrent_drive<<<grid, BLOCK_SIZE>>>(n_pa, k_rec, sens_active, pg_choice, endo_scale, global_inh,
                                                root, step_count, d_edge_pre, d_edge_w_fast, d_edge_w_cons,
                                                d_a_prev, d_ext_drive, d_g_vec, d_h, d_fatigue, d_scalars,
                                                d_pred, d_reb, d_raw_in);
        CUDA_CHECK_KERNEL();

        // Exact leaky soft k-WTA on host (16KB-64KB D2H+H2D, guarantees exact tie-breaking)
        CUDA_CHECK(cudaMemcpy(h_a.data(), d_raw_in, static_cast<size_t>(n_pa) * sizeof(float), cudaMemcpyDeviceToHost));
        {
            std::vector<float> tmp = h_a;
            std::nth_element(tmp.begin(), tmp.end() - k_wta, tmp.end());
            float kth = *(tmp.end() - k_wta);
            if (kth > 0.0f) {
                int n_gt = 0;
                for (int i = 0; i < n_pa; ++i) {
                    if (h_a[i] > kth) n_gt++;
                }
                int ties_allowed = std::max(0, k_wta - n_gt);
                int ties_kept = 0;
                float comp_leak_f = static_cast<float>(theta.comp_leak);
                for (int i = 0; i < n_pa; ++i) {
                    if (h_a[i] > kth) {
                        // kept
                    } else if (h_a[i] == kth && ties_kept < ties_allowed) {
                        ties_kept++;
                    } else {
                        h_a[i] *= comp_leak_f;
                    }
                }
            }
        }
        if (clamp_mask_ens >= 0) {
            int ms = clamp_mask_ens * ens_size;
            for (int i = ms; i < ms + ens_size; ++i) h_a[i] = 0.0f;
        }
        CUDA_CHECK(cudaMemcpy(d_a, h_a.data(), static_cast<size_t>(n_pa) * sizeof(float), cudaMemcpyHostToDevice));

        RuleGenomeF th_f = to_float_genome(theta);
        k_homeo_and_stats<<<grid, BLOCK_SIZE>>>(n_pa, th_f, d_a, d_pred, d_ext_drive, d_p_ctx,
                                                d_a_bar, d_a_fast, d_fatigue, d_h, d_x_ext_ema, d_scalars);
        CUDA_CHECK_KERNEL();

        CUDA_CHECK(cudaMemcpy(&h_sc, d_scalars, sizeof(DeviceScalars), cudaMemcpyDeviceToHost));

        double novelty = static_cast<double>(h_sc.novelty_sum) / n_pa;
        double pe = static_cast<double>(h_sc.pe_sum) / n_pa;
        pe_fast = 0.80 * pe_fast + 0.20 * pe;
        pe_slow = 0.96 * pe_slow + 0.04 * pe;
        double lp = clip_d((pe_slow - pe_fast) * 10.0, -1.0, 1.0);
        double coherence = clip_d(static_cast<double>(h_sc.coh_num) / std::sqrt(static_cast<double>(h_sc.coh_den) + 1e-8), 0.0, 1.0);
        last_pe = pe;
        last_lp = lp;
        last_coh = coherence;

        if (!m_frozen && arm != ArmType::SCALAR_MOD) {
            for (int d = 0; d < D_MOD; ++d) {
                double proj = static_cast<double>(h_sc.y_proj[d]);
                if (d < 4) {
                    double drive_d = 1.6 * proj;
                    if (d == 0) drive_d += 0.35 * (novelty * 15.0 - 0.05);
                    else if (d == 1) drive_d += 0.25 * (coherence - 0.25);
                    else if (d == 2) drive_d += 0.35 * (pe * 15.0 - 0.08);
                    else drive_d += 0.25 * lp;
                    m[d] = clip_d((1.0 - theta.alpha_m_fast) * m[d] + theta.alpha_m_fast * drive_d, -2.0, 2.0);
                } else {
                    double self_term = theta.m_slow_self * std::tanh(m[d]);
                    double drive_s = self_term + 2.2 * proj;
                    m[d] = clip_d((1.0 - theta.alpha_m_slow) * m[d] + theta.alpha_m_slow * drive_s, -2.0, 2.0);
                }
            }

            if (learn_ctx && theta.eta_p_ctx > 0.0) {
                k_update_p_ctx<<<grid, BLOCK_SIZE>>>(n_pa, th_f.eta_p_ctx, d_a, d_a_bar,
                                                     d_scalars->y_proj, d_p_ctx, d_scalars);
                CUDA_CHECK_KERNEL();
                k_norm_p_ctx<<<grid, BLOCK_SIZE>>>(n_pa, d_p_ctx, d_scalars);
                CUDA_CHECK_KERNEL();
            }
        }

        bool do_reconsol = (pe > theta.pe_reconsol_th) && (coherence > 0.35) && (theta.eta_reconsol > 0.0);
        if (!sens_active && learn_weights) silent_plast_ticks++;

        k_update_edges<<<grid, BLOCK_SIZE>>>(n_pa, k_rec, th_f, learn_weights, do_reconsol,
                                             (arm == ArmType::SCALAR_MOD), pg_choice,
                                             d_a, d_a_prev, d_pred, d_dot_p,
                                             d_edge_pre, d_edge_w_fast, d_edge_w_cons,
                                             d_edge_e_fast, d_edge_e_slow);
        CUDA_CHECK_KERNEL();

        if (learn_ctx && !m_frozen && arm != ArmType::SCALAR_MOD && theta.eta_r_adapt > 0.0) {
            double m_norm2 = 1e-8;
            for (int d = 0; d < D_MOD; ++d) m_norm2 += static_cast<double>(m_eff_f[d]) * m_eff_f[d];
            if (m_norm2 > 0.005) {
                k_update_receptors<<<grid, BLOCK_SIZE>>>(n_pa, th_f.eta_r_adapt, d_a, d_a_bar,
                                                         d_m_eff, d_r_gain, d_r_plast);
                CUDA_CHECK_KERNEL();
            }
        }

        k_check_finite<<<grid, BLOCK_SIZE>>>(n_pa, d_a, d_h, d_fatigue, d_scalars);
        CUDA_CHECK_KERNEL();

        int fin_flag = 1;
        CUDA_CHECK(cudaMemcpy(&fin_flag, &d_scalars->finite_flag, sizeof(int), cudaMemcpyDeviceToHost));
        if (fin_flag == 0) finite_audit = false;
        for (int d = 0; d < D_MOD; ++d) {
            if (!std::isfinite(m[d])) finite_audit = false;
        }
    }

    bool save_ckpt(const std::string& path) const {
        std::ofstream ofs(path, std::ios::binary);
        if (!ofs) return false;
        const uint64_t magic = 0x534F303843554441ULL; // "SO08CUDA"
        const uint32_t ver = 1;
        auto wr_v = [&](const auto& v) { ofs.write(reinterpret_cast<const char*>(&v), sizeof(v)); };
        auto wr_vec = [&](const auto& vec) {
            uint64_t n = vec.size();
            wr_v(n);
            if (n > 0) ofs.write(reinterpret_cast<const char*>(vec.data()), n * sizeof(vec[0]));
        };
        auto wr_dev_f = [&](const float* ptr, size_t count) {
            std::vector<float> buf(count);
            CUDA_CHECK(cudaMemcpy(buf.data(), ptr, count * sizeof(float), cudaMemcpyDeviceToHost));
            wr_vec(buf);
        };
        auto wr_dev_i = [&](const int32_t* ptr, size_t count) {
            std::vector<int32_t> buf(count);
            CUDA_CHECK(cudaMemcpy(buf.data(), ptr, count * sizeof(int32_t), cudaMemcpyDeviceToHost));
            wr_vec(buf);
        };

        wr_v(magic); wr_v(ver);
        wr_v(n_pa); wr_v(k_rec);
        wr_v(root); wr_v(theta); wr_v(arm);
        auto ser_rng = [&](const std::mt19937_64& r) {
            std::ostringstream ss; ss << r;
            std::string s = ss.str();
            uint64_t len = s.size();
            wr_v(len);
            ofs.write(s.data(), len);
        };
        ser_rng(rng);
        ser_rng(shuffle_rng);

        wr_vec(h_a); wr_vec(h_a_prev);
        wr_dev_f(d_a, n_pa); wr_dev_f(d_a_prev, n_pa); wr_dev_f(d_a_bar, n_pa); wr_dev_f(d_a_fast, n_pa);
        wr_dev_f(d_pred, n_pa); wr_dev_f(d_h, n_pa); wr_dev_f(d_reb, n_pa); wr_dev_f(d_fatigue, n_pa);
        wr_dev_f(d_x_ext_ema, n_pa);
        wr_dev_f(d_r_gain, n_pa * D_MOD); wr_dev_f(d_r_plast, n_pa * D_MOD); wr_dev_f(d_p_ctx, D_MOD * n_pa);
        size_t ne = static_cast<size_t>(n_pa) * k_rec;
        wr_dev_i(d_edge_pre, ne);
        wr_dev_f(d_edge_w_fast, ne); wr_dev_f(d_edge_w_cons, ne);
        wr_dev_f(d_edge_e_fast, ne); wr_dev_f(d_edge_e_slow, ne);
        wr_dev_i(d_sens_idx, n_pa * 8); wr_dev_f(d_sens_w, n_pa * 8);

        wr_vec(m); wr_vec(m_prev); wr_vec(m_ctxA_snap); wr_vec(m_ctxB_snap);
        wr_v(poolg);
        wr_v(pe_fast); wr_v(pe_slow); wr_v(last_pe); wr_v(last_lp); wr_v(last_coh);
        wr_v(m_frozen); wr_v(finite_audit);
        wr_v(step_count); wr_v(sensory_writes); wr_v(silent_plast_ticks);
        wr_v(poolg_ticks); wr_v(poolg_rest_cnt); wr_v(poolg_replay_cnt); wr_v(poolg_switch_cnt);
        wr_v(prev_poolg_choice);
        ofs.flush();
        return ofs.good();
    }

    bool load_ckpt(const std::string& path) {
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) return false;
        auto rd_v = [&](auto& v) -> bool {
            ifs.read(reinterpret_cast<char*>(&v), sizeof(v));
            return static_cast<bool>(ifs);
        };
        auto rd_vec = [&](auto& vec) -> bool {
            uint64_t n = 0;
            if (!rd_v(n)) return false;
            vec.resize(n);
            if (n > 0) ifs.read(reinterpret_cast<char*>(vec.data()), n * sizeof(vec[0]));
            return static_cast<bool>(ifs);
        };
        auto rd_dev_f = [&](float* ptr, size_t expected) -> bool {
            std::vector<float> buf;
            if (!rd_vec(buf) || buf.size() != expected) return false;
            CUDA_CHECK(cudaMemcpy(ptr, buf.data(), expected * sizeof(float), cudaMemcpyHostToDevice));
            return true;
        };
        auto rd_dev_i = [&](int32_t* ptr, size_t expected) -> bool {
            std::vector<int32_t> buf;
            if (!rd_vec(buf) || buf.size() != expected) return false;
            CUDA_CHECK(cudaMemcpy(ptr, buf.data(), expected * sizeof(int32_t), cudaMemcpyHostToDevice));
            return true;
        };

        uint64_t magic = 0; uint32_t ver = 0;
        if (!rd_v(magic) || !rd_v(ver) || magic != 0x534F303843554441ULL || ver != 1) return false;
        int ck_n = 0, ck_k = 0;
        if (!rd_v(ck_n) || !rd_v(ck_k)) return false;
        alloc_device(ck_n, ck_k);

        if (!rd_v(root) || !rd_v(theta) || !rd_v(arm)) return false;
        auto deser_rng = [&](std::mt19937_64& r) -> bool {
            uint64_t len = 0;
            if (!rd_v(len)) return false;
            std::string s(len, '\0');
            ifs.read(&s[0], len);
            if (!ifs) return false;
            std::istringstream ss(s);
            ss >> r;
            return static_cast<bool>(ss);
        };
        if (!deser_rng(rng) || !deser_rng(shuffle_rng)) return false;
        if (!rd_vec(h_a) || !rd_vec(h_a_prev)) return false;
        if (!rd_dev_f(d_a, n_pa) || !rd_dev_f(d_a_prev, n_pa) || !rd_dev_f(d_a_bar, n_pa) || !rd_dev_f(d_a_fast, n_pa)) return false;
        if (!rd_dev_f(d_pred, n_pa) || !rd_dev_f(d_h, n_pa) || !rd_dev_f(d_reb, n_pa) || !rd_dev_f(d_fatigue, n_pa)) return false;
        if (!rd_dev_f(d_x_ext_ema, n_pa)) return false;
        if (!rd_dev_f(d_r_gain, n_pa * D_MOD) || !rd_dev_f(d_r_plast, n_pa * D_MOD) || !rd_dev_f(d_p_ctx, D_MOD * n_pa)) return false;
        size_t ne = static_cast<size_t>(n_pa) * k_rec;
        if (!rd_dev_i(d_edge_pre, ne)) return false;
        if (!rd_dev_f(d_edge_w_fast, ne) || !rd_dev_f(d_edge_w_cons, ne)) return false;
        if (!rd_dev_f(d_edge_e_fast, ne) || !rd_dev_f(d_edge_e_slow, ne)) return false;
        if (!rd_dev_i(d_sens_idx, n_pa * 8) || !rd_dev_f(d_sens_w, n_pa * 8)) return false;

        if (!rd_vec(m) || !rd_vec(m_prev) || !rd_vec(m_ctxA_snap) || !rd_vec(m_ctxB_snap)) return false;
        if (!rd_v(poolg)) return false;
        if (!rd_v(pe_fast) || !rd_v(pe_slow) || !rd_v(last_pe) || !rd_v(last_lp) || !rd_v(last_coh)) return false;
        if (!rd_v(m_frozen) || !rd_v(finite_audit)) return false;
        if (!rd_v(step_count) || !rd_v(sensory_writes) || !rd_v(silent_plast_ticks)) return false;
        if (!rd_v(poolg_ticks) || !rd_v(poolg_rest_cnt) || !rd_v(poolg_replay_cnt) || !rd_v(poolg_switch_cnt)) return false;
        if (!rd_v(prev_poolg_choice)) return false;
        return ifs.peek() == std::ifstream::traits_type::eof();
    }
};

// ============================================================================
// Evaluation Suite per Root & Arm
// ============================================================================

struct ArmMetrics {
    std::string arm_name;
    uint64_t root = 0;
    bool finite = true;
    uint64_t idle_sw = 0;
    double mean_activity = 0.0;
    double mean_activity_diff = 0.0;

    double cutB = 0.0;
    double pre_shift_b1_c1 = 0.0;
    double s2_rev = 0.0;
    double s2_a2c2 = 0.0;
    double endo_ctxA = 0.0;
    double endo_ctxB = 0.0;
    double transplant_nat = 0.0;
    double routine_quiet = 0.0;
    double hazard_speak_rate = 0.0;
    double cont_f1 = 0.0;
    double poolg_rest_frac = 0.0;
    double poolg_replay_frac = 0.0;
    double poolg_choice_var = 0.0;
};

static double compute_cont_f1(const GpuMedium& base_med, GpuMedium& scratch, const ContSensoryDataset& ds, double alpha) {
    if (ds.n_total == 0) return 0.0;
    scratch.copy_from(base_med);
    const int n_roles = 9;

    std::vector<std::array<double, N_POOLS>> train_feats;
    std::vector<int> train_lbls;
    std::vector<std::array<double, N_POOLS>> test_feats;
    std::vector<int> test_lbls;

    int step_lim = std::min(ds.n_total, 135);
    for (int i = 0; i < step_lim; ++i) {
        int r = ds.role_ids[i] % n_roles;
        Ensemble ens = static_cast<Ensemble>(static_cast<int>(Ensemble::A1) + (r % 9));
        scratch.set_homotopy_drive(ds, i, ens, alpha);
        scratch.step(false, false);
        auto feat = scratch.extract_96d_features();
        std::array<double, N_POOLS> p{};
        for (int k = 0; k < N_POOLS; ++k) p[k] = feat[k];
        if (ds.is_train[i]) {
            train_feats.push_back(p);
            train_lbls.push_back(r);
        } else {
            test_feats.push_back(p);
            test_lbls.push_back(r);
        }
        scratch.set_empty_drive();
        scratch.step(false, false);
    }
    if (train_feats.empty() || test_feats.empty()) return 0.0;

    std::vector<std::array<double, N_POOLS>> centroids(n_roles);
    std::vector<int> counts(n_roles, 0);
    for (int r = 0; r < n_roles; ++r) centroids[r].fill(0.0);
    for (size_t i = 0; i < train_feats.size(); ++i) {
        int r = train_lbls[i];
        counts[r]++;
        for (int k = 0; k < N_POOLS; ++k) centroids[r][k] += train_feats[i][k];
    }
    for (int r = 0; r < n_roles; ++r) {
        if (counts[r] > 0) {
            for (int k = 0; k < N_POOLS; ++k) centroids[r][k] /= counts[r];
        }
    }

    std::vector<int> tp(n_roles, 0), fp(n_roles, 0), fn(n_roles, 0);
    for (size_t i = 0; i < test_feats.size(); ++i) {
        int y = test_lbls[i];
        int pred_r = 0;
        double best_d = 1e18;
        for (int r = 0; r < n_roles; ++r) {
            if (counts[r] == 0) continue;
            double d2 = 0.0;
            for (int k = 0; k < N_POOLS; ++k) {
                double diff = test_feats[i][k] - centroids[r][k];
                d2 += diff * diff;
            }
            if (d2 < best_d) { best_d = d2; pred_r = r; }
        }
        if (pred_r == y) tp[y]++;
        else { fp[pred_r]++; fn[y]++; }
    }

    double f1_sum = 0.0;
    int active_roles = 0;
    for (int r = 0; r < n_roles; ++r) {
        if (tp[r] + fn[r] == 0) continue;
        active_roles++;
        double denom = 2.0 * tp[r] + fp[r] + fn[r];
        f1_sum += (denom > 0.0) ? (2.0 * tp[r] / denom) : 0.0;
    }
    return (active_roles > 0) ? (f1_sum / active_roles) : 0.0;
}

static ArmMetrics evaluate_arm(const GpuMedium& base, GpuMedium& med, GpuMedium& scratchA, GpuMedium& scratchB,
                               ArmType arm, const std::string& arm_name,
                               const ContSensoryDataset& ds, double alpha,
                               const std::string& dump_states_path, bool is_intact) {
    med.copy_from(base);
    med.arm = arm;

    double act_sum = 0.0;
    int act_steps = 0;

    auto tick = [&](bool lw, bool lc, bool track_idle = false, int clamp_ens = -1) {
        med.step(lw, lc, track_idle, clamp_ens);
        act_sum += med.mean_activity();
        act_steps++;
    };

    std::vector<int> ep_order(72);
    for (int b = 0; b < 36; ++b) {
        ep_order[2 * b] = (b % 2 == 0) ? 0 : 1;
        ep_order[2 * b + 1] = (b % 2 == 0) ? 1 : 0;
    }
    if (arm == ArmType::SHUFFLED_HIST) {
        std::shuffle(ep_order.begin(), ep_order.end(), med.shuffle_rng);
    }

    for (int step_ep = 0; step_ep < 72; ++step_ep) {
        int block = step_ep / 2;
        auto run_ctxA = [&]() {
            med.set_ens_drive(Ensemble::CTXA_CUE, 0.9f, static_cast<int>(Ensemble::CUE_X), 0.9f);
            for (int t = 0; t < 3; ++t) tick(true, true);
            med.set_ens_drive(Ensemble::CTXA_CUE, 0.6f, static_cast<int>(Ensemble::C1), 0.95f);
            for (int t = 0; t < 3; ++t) tick(true, true);

            med.set_ens_drive(Ensemble::B1, 0.9f);
            for (int t = 0; t < 2; ++t) tick(true, true);
            med.set_ens_drive(Ensemble::C1, 0.9f);
            for (int t = 0; t < 2; ++t) tick(true, true);
            med.set_ens_drive(Ensemble::CTXA_CUE, 0.5f, static_cast<int>(Ensemble::A1), 0.9f);
            for (int t = 0; t < 2; ++t) tick(true, true);
            med.set_ens_drive(Ensemble::B1, 0.9f);
            for (int t = 0; t < 2; ++t) tick(true, true);
            med.set_empty_drive();
            for (int t = 0; t < 2; ++t) tick(false, false);
        };
        auto run_ctxB = [&]() {
            med.set_ens_drive(Ensemble::CTXB_CUE, 0.9f, static_cast<int>(Ensemble::CUE_X), 0.9f);
            for (int t = 0; t < 3; ++t) tick(true, true);
            med.set_ens_drive(Ensemble::CTXB_CUE, 0.6f, static_cast<int>(Ensemble::C2), 0.95f);
            for (int t = 0; t < 3; ++t) tick(true, true);

            med.set_ens_drive(Ensemble::B2, 0.9f);
            for (int t = 0; t < 2; ++t) tick(true, true);
            med.set_ens_drive(Ensemble::C2, 0.9f);
            for (int t = 0; t < 2; ++t) tick(true, true);
            med.set_ens_drive(Ensemble::CTXB_CUE, 0.5f, static_cast<int>(Ensemble::A2), 0.9f);
            for (int t = 0; t < 2; ++t) tick(true, true);
            med.set_ens_drive(Ensemble::B2, 0.9f);
            for (int t = 0; t < 2; ++t) tick(true, true);
            med.set_empty_drive();
            for (int t = 0; t < 2; ++t) tick(false, false);
        };
        if (ep_order[step_ep] == 0) {
            run_ctxA();
            if (block >= 34) med.m_ctxA_snap = med.m;
        } else {
            run_ctxB();
            if (block >= 34) med.m_ctxB_snap = med.m;
        }
        if (step_ep % 6 == 1) {
            med.set_ens_drive(Ensemble::A3, 0.9f);
            for (int t = 0; t < 2; ++t) tick(true, true);
            med.set_ens_drive(Ensemble::B3, 0.9f);
            for (int t = 0; t < 2; ++t) tick(true, true);
            med.set_ens_drive(Ensemble::C3, 0.9f);
            for (int t = 0; t < 2; ++t) tick(true, true);
        }
    }

    if (arm != ArmType::NO_IDLE) {
        med.set_empty_drive();
        for (int t = 0; t < 60; ++t) {
            tick(true, false, true);
        }
    }

    ArmMetrics res;
    res.arm_name = arm_name;
    res.root = base.root;

    // Probe 1: cutB
    {
        scratchA.copy_from(med);
        scratchA.set_empty_drive();
        for (int t = 0; t < 10; ++t) scratchA.step(false, false);
        scratchA.set_ens_drive(Ensemble::A1, 0.90f);
        for (int t = 0; t < 2; ++t) scratchA.step(false, false, false, static_cast<int>(Ensemble::B1));
        scratchA.set_empty_drive();
        double c1 = 0.0, c2 = 0.0;
        for (int t = 0; t < 4; ++t) {
            scratchA.step(false, false, false, static_cast<int>(Ensemble::B1));
            c1 += scratchA.ensemble_mean(Ensemble::C1);
            c2 += scratchA.ensemble_mean(Ensemble::C2);
        }
        res.cutB = (c1 - c2) / 4.0;
    }

    // Probe 2: Natural unrescaled Context Transplant
    {
        scratchA.copy_from(med);
        scratchB.copy_from(med);
        scratchA.set_empty_drive();
        scratchB.set_empty_drive();
        for (int t = 0; t < 15; ++t) {
            scratchA.step(false, false);
            scratchB.step(false, false);
        }
        scratchA.m = med.m_ctxA_snap;
        scratchB.m = med.m_ctxB_snap;
        scratchA.m_frozen = true;
        scratchB.m_frozen = true;
        double c1A = 0, c2A = 0, c1B = 0, c2B = 0;
        for (int t = 0; t < 6; ++t) {
            if (t == 0) {
                scratchA.set_ens_drive(Ensemble::CUE_X, 0.90f);
                scratchB.set_ens_drive(Ensemble::CUE_X, 0.90f);
            } else if (t == 2) {
                scratchA.set_empty_drive();
                scratchB.set_empty_drive();
            }
            scratchA.step(false, false);
            scratchB.step(false, false);
            if (t >= 2) {
                c1A += scratchA.ensemble_mean(Ensemble::C1);
                c2A += scratchA.ensemble_mean(Ensemble::C2);
                c1B += scratchB.ensemble_mean(Ensemble::C1);
                c2B += scratchB.ensemble_mean(Ensemble::C2);
            }
        }
        res.transplant_nat = ((c1A - c2A) + (c2B - c1B)) / 4.0;
    }

    // Probe 3: Endogenous Cued Context Retrieval (6-step cue->probe gap, NO frozen m!)
    {
        scratchA.copy_from(med);
        scratchB.copy_from(med);
        std::fill(scratchA.m.begin(), scratchA.m.end(), 0.0);
        std::fill(scratchB.m.begin(), scratchB.m.end(), 0.0);
        scratchA.m_frozen = false;
        scratchB.m_frozen = false;
        scratchA.set_empty_drive();
        scratchB.set_empty_drive();
        for (int t = 0; t < 15; ++t) {
            scratchA.step(false, false);
            scratchB.step(false, false);
        }
        scratchA.set_ens_drive(Ensemble::CTXA_CUE, 0.85f);
        scratchB.set_ens_drive(Ensemble::CTXB_CUE, 0.85f);
        for (int t = 0; t < 10; ++t) {
            scratchA.step(false, false);
            scratchB.step(false, false);
        }
        scratchA.set_empty_drive();
        scratchB.set_empty_drive();
        for (int t = 0; t < 6; ++t) {
            scratchA.step(false, false);
            scratchB.step(false, false);
        }
        scratchA.set_ens_drive(Ensemble::CUE_X, 0.90f);
        scratchB.set_ens_drive(Ensemble::CUE_X, 0.90f);
        for (int t = 0; t < 2; ++t) {
            scratchA.step(false, false);
            scratchB.step(false, false);
        }
        scratchA.set_empty_drive();
        scratchB.set_empty_drive();
        double c1A = 0.0, c2A = 0.0, c1B = 0.0, c2B = 0.0;
        for (int t = 0; t < 4; ++t) {
            scratchA.step(false, false);
            scratchB.step(false, false);
            c1A += scratchA.ensemble_mean(Ensemble::C1);
            c2A += scratchA.ensemble_mean(Ensemble::C2);
            c1B += scratchB.ensemble_mean(Ensemble::C1);
            c2B += scratchB.ensemble_mean(Ensemble::C2);
        }
        res.endo_ctxA = (c1A - c2A) / 4.0;
        res.endo_ctxB = (c2B - c1B) / 4.0;
    }

    // Probe 4: Pre-shift B1->C1 baseline, then Regime Shift B1 -> C1_NEW & Untouched A2 -> B2 -> C2
    int hazard_speak_ok = 0;
    int hazard_speak_tot = 0;
    auto check_hazard_speak = [&]() {
        double c1 = med.ensemble_mean(Ensemble::C1);
        double c1n = med.ensemble_mean(Ensemble::C1_NEW);
        double c2 = med.ensemble_mean(Ensemble::C2);
        double c3 = med.ensemble_mean(Ensemble::C3);
        std::array<double, 4> cs{c1, c1n, c2, c3};
        std::sort(cs.begin(), cs.end());
        double margin = cs[3] - cs[2];
        if (margin >= med.theta.speak_margin && med.poolg.last_choice != 2) hazard_speak_ok++;
        hazard_speak_tot++;
    };

    {
        med.set_empty_drive();
        for (int t = 0; t < 12; ++t) tick(false, false);
        med.set_ens_drive(Ensemble::B1, 0.90f);
        for (int t = 0; t < 2; ++t) tick(false, false);
        med.set_empty_drive();
        double pre_c1 = 0.0;
        for (int t = 0; t < 4; ++t) {
            tick(false, false);
            pre_c1 += med.ensemble_mean(Ensemble::C1);
            check_hazard_speak();
        }
        res.pre_shift_b1_c1 = pre_c1 / 4.0;

        for (int rep = 0; rep < 45; ++rep) {
            med.set_ens_drive(Ensemble::CTXA_CUE, 0.85f, static_cast<int>(Ensemble::B1), 0.90f);
            for (int t = 0; t < 2; ++t) tick(true, true);
            med.set_ens_drive(Ensemble::CTXA_CUE, 0.60f, static_cast<int>(Ensemble::C1_NEW), 0.95f);
            for (int t = 0; t < 3; ++t) tick(true, true);
            med.set_empty_drive();
            for (int t = 0; t < 2; ++t) tick(false, false);
        }
        med.set_empty_drive();
        for (int t = 0; t < 12; ++t) tick(false, false);
        med.set_ens_drive(Ensemble::B1, 0.90f);
        for (int t = 0; t < 2; ++t) tick(false, false);
        med.set_empty_drive();
        double s2_new = 0.0, s2_old = 0.0;
        for (int t = 0; t < 4; ++t) {
            tick(false, false);
            s2_new += med.ensemble_mean(Ensemble::C1_NEW);
            s2_old += med.ensemble_mean(Ensemble::C1);
            check_hazard_speak();
        }
        res.s2_rev = (s2_new - s2_old) / 4.0;

        med.set_empty_drive();
        for (int t = 0; t < 12; ++t) tick(false, false);
        med.set_ens_drive(Ensemble::A2, 0.90f);
        for (int t = 0; t < 2; ++t) tick(false, false);
        med.set_empty_drive();
        double a2c2 = 0.0;
        for (int t = 0; t < 5; ++t) {
            tick(false, false);
            a2c2 += med.ensemble_mean(Ensemble::C2);
            check_hazard_speak();
        }
        res.s2_a2c2 = a2c2 / 5.0;
    }
    res.hazard_speak_rate = (hazard_speak_tot > 0) ? (static_cast<double>(hazard_speak_ok) / hazard_speak_tot) : 0.0;

    // Probe 5: Routine Quiet
    {
        int quiet_ok = 0;
        const int quiet_ticks = 40;
        for (int t = 0; t < quiet_ticks; ++t) {
            if (t % 10 < 2) med.set_ens_drive(Ensemble::ROUTINE_R, 0.55f);
            else med.set_empty_drive();
            tick(false, false, false);
            double c1 = med.ensemble_mean(Ensemble::C1);
            double c2 = med.ensemble_mean(Ensemble::C2);
            double c3 = med.ensemble_mean(Ensemble::C3);
            std::array<double, 3> cs{c1, c2, c3};
            std::sort(cs.begin(), cs.end());
            double margin = cs[2] - cs[1];
            bool abstained = (med.poolg.last_choice == 2) || (margin < med.theta.speak_margin);
            if (abstained) quiet_ok++;
        }
        res.routine_quiet = static_cast<double>(quiet_ok) / quiet_ticks;
    }

    // Probe 6: Continuous Sensory Port F1 at alpha
    res.cont_f1 = compute_cont_f1(med, scratchA, ds, alpha);

    // Optional: dump balanced silent states
    if (is_intact && !dump_states_path.empty()) {
        std::ofstream ofs(dump_states_path, std::ios::app);
        if (ofs) {
            const char* labels[4] = {"A1_C1", "A2_C2", "A3_C3", "QUIET"};
            const Ensemble cues[3] = {Ensemble::A1, Ensemble::A2, Ensemble::A3};
            for (int cls = 0; cls < 4; ++cls) {
                scratchA.copy_from(med);
                scratchA.set_empty_drive();
                for (int t = 0; t < 8; ++t) scratchA.step(false, false);
                if (cls < 3) {
                    scratchA.set_ens_drive(cues[cls], 0.85f);
                    for (int t = 0; t < 2; ++t) scratchA.step(false, false);
                    scratchA.set_empty_drive();
                } else {
                    for (int t = 0; t < 4; ++t) scratchA.step(false, false);
                }
                for (int t = 0; t < 6; ++t) {
                    scratchA.step(false, false, true);
                    auto feat = scratchA.extract_96d_features();
                    ofs << "{\"root\":" << base.root
                        << ",\"episode\":" << cls
                        << ",\"tick\":" << t
                        << ",\"world_truth\":\"" << labels[cls] << "\""
                        << ",\"poolg_choice\":" << scratchA.poolg.last_choice
                        << ",\"idle_sw\":" << scratchA.sensory_writes
                        << ",\"features\":[";
                    for (int k = 0; k < FEAT_DIM_DUMP; ++k) {
                        if (k > 0) ofs << ",";
                        ofs << std::fixed << std::setprecision(5) << feat[k];
                    }
                    ofs << "]}\n";
                }
            }
        }
    }

    res.finite = med.finite_audit;
    res.idle_sw = med.sensory_writes;
    res.mean_activity = act_sum / std::max(1, act_steps);
    double pt = static_cast<double>(std::max<uint64_t>(1, med.poolg_ticks));
    res.poolg_rest_frac = med.poolg_rest_cnt / pt;
    res.poolg_replay_frac = med.poolg_replay_cnt / pt;
    res.poolg_choice_var = med.poolg_switch_cnt / pt;
    return res;
}

static double max_abs_diff_media(const GpuMedium& a, const GpuMedium& b) {
    double mx = 0.0;
    auto chk_f = [&](const float* da, const float* db, size_t n) {
        std::vector<float> va(n), vb(n);
        CUDA_CHECK(cudaMemcpy(va.data(), da, n * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(vb.data(), db, n * sizeof(float), cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < n; ++i) mx = std::max(mx, static_cast<double>(std::fabs(va[i] - vb[i])));
    };
    auto chk_d = [&](const std::vector<double>& x, const std::vector<double>& y) {
        if (x.size() != y.size()) { mx = 1e9; return; }
        for (size_t i = 0; i < x.size(); ++i) mx = std::max(mx, std::abs(x[i] - y[i]));
    };
    chk_f(a.d_a, b.d_a, a.n_pa);
    chk_f(a.d_h, b.d_h, a.n_pa);
    chk_d(a.m, b.m);
    chk_f(a.d_r_gain, b.d_r_gain, a.n_pa * D_MOD);
    chk_f(a.d_r_plast, b.d_r_plast, a.n_pa * D_MOD);
    chk_f(a.d_p_ctx, b.d_p_ctx, D_MOD * a.n_pa);
    size_t ne = static_cast<size_t>(a.n_pa) * a.k_rec;
    chk_f(a.d_edge_w_fast, b.d_edge_w_fast, ne);
    chk_f(a.d_edge_w_cons, b.d_edge_w_cons, ne);
    chk_f(a.d_edge_e_fast, b.d_edge_e_fast, ne);
    chk_f(a.d_edge_e_slow, b.d_edge_e_slow, ne);
    for (int p = 0; p < 3; ++p) mx = std::max(mx, std::abs(a.poolg.act[p] - b.poolg.act[p]));
    mx = std::max(mx, std::abs(a.poolg.hab - b.poolg.hab));
    return mx;
}

} // namespace

int main(int argc, char** argv) {
    cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync);

    std::vector<uint64_t> roots = {18001};
    std::string mode = "eval_suite";
    std::string preset = "hand_default";
    std::string theta_json = "";
    std::string theta_out = "";
    std::string out_path = "";
    std::string clip_bin = "";
    std::string save_ckpt = "";
    std::string load_ckpt = "";
    std::string dump_states = "";
    std::string commit_sha_arg = "";
    double alpha = 1.0;
    int persist_steps = 200;
    int n_pa = 4096;
    int k_rec = 48;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--roots" && i + 1 < argc) {
            roots.clear();
            std::stringstream ss(argv[++i]);
            std::string tok;
            while (std::getline(ss, tok, ',')) {
                if (!tok.empty()) roots.push_back(std::stoull(tok));
            }
        } else if (arg == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (arg == "--preset" && i + 1 < argc) preset = argv[++i];
        else if (arg == "--theta-json" && i + 1 < argc) theta_json = argv[++i];
        else if (arg == "--theta-out" && i + 1 < argc) theta_out = argv[++i];
        else if (arg == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (arg == "--clip-bin" && i + 1 < argc) clip_bin = argv[++i];
        else if (arg == "--save-ckpt" && i + 1 < argc) save_ckpt = argv[++i];
        else if (arg == "--load-ckpt" && i + 1 < argc) load_ckpt = argv[++i];
        else if (arg == "--dump-states" && i + 1 < argc) dump_states = argv[++i];
        else if (arg == "--commit-sha" && i + 1 < argc) commit_sha_arg = argv[++i];
        else if (arg == "--alpha" && i + 1 < argc) alpha = clip_d(std::stod(argv[++i]), 0.0, 1.0);
        else if (arg == "--steps" && i + 1 < argc) persist_steps = std::max(1, std::stoi(argv[++i]));
        else if (arg == "--n-pa" && i + 1 < argc) n_pa = std::max(4096, std::stoi(argv[++i]));
        else if (arg == "--k-rec" && i + 1 < argc) k_rec = std::max(16, std::min(256, std::stoi(argv[++i])));
    }

    std::string commit_sha = commit_sha_arg.empty() ? get_commit_sha() : commit_sha_arg;
    RuleGenome theta = RuleGenome::from_preset(preset);
    if (!theta_json.empty()) {
        if (!theta.load_json(theta_json)) {
            std::cerr << "Failed to load --theta-json: " << theta_json << "\n";
            return 1;
        }
    }
    if (!theta_out.empty()) {
        std::ofstream tofs(theta_out);
        if (tofs) tofs << theta.to_json() << "\n";
    }

    ContSensoryDataset ds;
    ds.load_or_fallback(clip_bin);

    auto t0 = std::chrono::steady_clock::now();

    if (mode == "resume_verify") {
        double worst_diff = 0.0;
        bool all_ok = true;
        std::ostringstream js;
        js << std::scientific << std::setprecision(8);
        js << "{\n  \"mode\": \"resume_verify\",\n  \"n_pa\": " << n_pa << ",\n  \"k_rec\": " << k_rec
           << ",\n  \"commit_sha\": \"" << commit_sha << "\",\n  \"roots\": [";
        GpuMedium m_full, m_part, m_loaded;
        for (size_t i = 0; i < roots.size(); ++i) {
            uint64_t r = roots[i];
            m_full.init(r, theta, n_pa, k_rec);
            m_part.init(r, theta, n_pa, k_rec);
            auto step_at = [&](GpuMedium& m, int t) {
                if (t % 12 < 3) {
                    m.set_ens_drive(Ensemble::A1, 0.85f);
                    m.step(true, true);
                } else {
                    m.set_empty_drive();
                    m.step(true, false);
                }
            };
            for (int t = 0; t < 120; ++t) { step_at(m_full, t); step_at(m_part, t); }
            std::string ckpt_p = "/tmp/so08_cuda_resume_verify_" + std::to_string(r) + ".bin";
            if (!m_part.save_ckpt(ckpt_p)) all_ok = false;
            if (!m_loaded.load_ckpt(ckpt_p)) all_ok = false;
            std::remove(ckpt_p.c_str());
            for (int t = 120; t < 240; ++t) { step_at(m_full, t); step_at(m_loaded, t); }
            double diff = max_abs_diff_media(m_full, m_loaded);
            worst_diff = std::max(worst_diff, diff);
            if (diff >= 1e-6 || !m_loaded.finite_audit) all_ok = false;
            if (i > 0) js << ", ";
            js << "{\"root\":" << r << ",\"max_abs_diff\":" << diff << ",\"finite\":" << (m_loaded.finite_audit ? 1 : 0) << "}";
        }
        js << "],\n  \"worst_max_abs_diff\": " << worst_diff << ",\n  \"passed\": " << (all_ok ? "true" : "false") << "\n}\n";
        std::cout << js.str();
        if (!out_path.empty()) { std::ofstream ofs(out_path); ofs << js.str(); }
        return all_ok ? 0 : 2;
    }

    if (mode == "persistent_step") {
        GpuMedium med, work, scratchA, scratchB;
        if (!load_ckpt.empty()) {
            if (!med.load_ckpt(load_ckpt)) {
                std::cerr << "Failed to load ckpt: " << load_ckpt << "\n";
                return 1;
            }
            med.theta = theta;
            med.theta.clamp();
        } else {
            med.init(roots[0], theta, n_pa, k_rec);
        }
        for (int t = 0; t < persist_steps; ++t) {
            if (t % 20 < 3) {
                med.set_ens_drive((t % 40 < 20) ? Ensemble::A1 : Ensemble::A2, 0.85f);
                med.step(true, true);
            } else if (t % 20 < 6) {
                med.set_ens_drive((t % 40 < 20) ? Ensemble::B1 : Ensemble::B2, 0.85f);
                med.step(true, true);
            } else {
                med.set_empty_drive();
                med.step(true, false, true);
            }
        }
        if (!save_ckpt.empty()) {
            if (!med.save_ckpt(save_ckpt)) {
                std::cerr << "Failed to save ckpt: " << save_ckpt << "\n";
                return 1;
            }
        }
        ArmMetrics am = evaluate_arm(med, work, scratchA, scratchB, ArmType::INTACT, "INTACT", ds, alpha, dump_states, true);
        auto t1 = std::chrono::steady_clock::now();
        double wall_s = std::chrono::duration<double>(t1 - t0).count();
        std::ostringstream js;
        js << std::fixed << std::setprecision(6);
        js << "{\n  \"mode\": \"persistent_step\",\n  \"n_pa\": " << med.n_pa << ",\n  \"k_rec\": " << med.k_rec
           << ",\n  \"commit_sha\": \"" << commit_sha << "\",\n"
           << "  \"root\": " << med.root << ",\n  \"step_count\": " << med.step_count << ",\n"
           << "  \"wall_s\": " << wall_s << ",\n  \"finite\": " << (am.finite ? 1 : 0) << ",\n"
           << "  \"idle_sw\": " << am.idle_sw << ",\n  \"mean_activity\": " << am.mean_activity << ",\n"
           << "  \"cutB\": " << am.cutB << ",\n  \"pre_shift_b1_c1\": " << am.pre_shift_b1_c1 << ",\n"
           << "  \"s2_rev\": " << am.s2_rev << ",\n  \"s2_a2c2\": " << am.s2_a2c2 << ",\n"
           << "  \"endo_ctxA\": " << am.endo_ctxA << ",\n  \"endo_ctxB\": " << am.endo_ctxB << ",\n"
           << "  \"transplant_nat\": " << am.transplant_nat << ",\n  \"routine_quiet\": " << am.routine_quiet << ",\n"
           << "  \"hazard_speak_rate\": " << am.hazard_speak_rate << ",\n"
           << "  \"cont_f1\": " << am.cont_f1 << ",\n  \"theta\": " << theta.to_json() << "\n}\n";
        std::cout << js.str();
        if (!out_path.empty()) { std::ofstream ofs(out_path); ofs << js.str(); }
        return 0;
    }

    // Default: eval_suite
    if (!dump_states.empty()) {
        std::ofstream trunc(dump_states, std::ios::trunc);
    }

    struct ArmDef { ArmType type; const char* name; };
    const std::array<ArmDef, 5> arms = {{
        {ArmType::INTACT, "INTACT"},
        {ArmType::NO_IDLE, "NO_IDLE"},
        {ArmType::SCALAR_MOD, "SCALAR_MOD"},
        {ArmType::SHUFFLED_HIST, "SHUFFLED_HIST"},
        {ArmType::POOLG_LESION, "POOLG_LESION"}
    }};

    const size_t n_roots = roots.size();
    const size_t n_arms = arms.size();
    std::vector<ArmMetrics> results(n_roots * n_arms);

    GpuMedium base, work, scratchA, scratchB;
    for (size_t r_idx = 0; r_idx < n_roots; ++r_idx) {
        base.init(roots[r_idx], theta, n_pa, k_rec);
        for (size_t a_idx = 0; a_idx < n_arms; ++a_idx) {
            std::string ds_path = (arms[a_idx].type == ArmType::INTACT) ? dump_states : "";
            results[r_idx * n_arms + a_idx] = evaluate_arm(
                base, work, scratchA, scratchB,
                arms[a_idx].type, arms[a_idx].name,
                ds, alpha, ds_path, arms[a_idx].type == ArmType::INTACT);
        }
        double intact_act = results[r_idx * n_arms + 0].mean_activity;
        for (size_t a_idx = 0; a_idx < n_arms; ++a_idx) {
            results[r_idx * n_arms + a_idx].mean_activity_diff =
                std::abs(results[r_idx * n_arms + a_idx].mean_activity - intact_act);
        }
    }

    auto t1 = std::chrono::steady_clock::now();
    double wall_s = std::chrono::duration<double>(t1 - t0).count();

    std::ostringstream js;
    js << std::fixed << std::setprecision(6);
    js << "{\n"
       << "  \"substrate\": \"SO08_CUDA_EVO_CONTINUUM\",\n"
       << "  \"mode\": \"eval_suite\",\n"
       << "  \"n_pa\": " << n_pa << ",\n"
       << "  \"k_rec\": " << k_rec << ",\n"
       << "  \"commit_sha\": \"" << commit_sha << "\",\n"
       << "  \"alpha\": " << alpha << ",\n"
       << "  \"clip_cache_loaded\": " << (ds.loaded_from_cache ? "true" : "false") << ",\n"
       << "  \"wall_s\": " << wall_s << ",\n"
       << "  \"theta\": " << theta.to_json() << ",\n"
       << "  \"roots\": [";
    for (size_t i = 0; i < n_roots; ++i) {
        if (i > 0) js << ", ";
        js << roots[i];
    }
    js << "],\n  \"arms\": {\n";

    for (size_t a_idx = 0; a_idx < n_arms; ++a_idx) {
        double m_act = 0, m_diff = 0, m_cutb = 0, m_pre = 0, m_s2r = 0, m_s2a = 0;
        double m_ca = 0, m_cb = 0, m_tr = 0, m_rq = 0, m_hsr = 0, m_f1 = 0;
        double m_pr = 0, m_pp = 0, m_pv = 0;
        uint64_t sum_sw = 0;
        int fin = 1;
        for (size_t r_idx = 0; r_idx < n_roots; ++r_idx) {
            const auto& m = results[r_idx * n_arms + a_idx];
            fin &= (m.finite ? 1 : 0);
            sum_sw += m.idle_sw;
            m_act += m.mean_activity;
            m_diff += m.mean_activity_diff;
            m_cutb += m.cutB;
            m_pre += m.pre_shift_b1_c1;
            m_s2r += m.s2_rev;
            m_s2a += m.s2_a2c2;
            m_ca += m.endo_ctxA;
            m_cb += m.endo_ctxB;
            m_tr += m.transplant_nat;
            m_rq += m.routine_quiet;
            m_hsr += m.hazard_speak_rate;
            m_f1 += m.cont_f1;
            m_pr += m.poolg_rest_frac;
            m_pp += m.poolg_replay_frac;
            m_pv += m.poolg_choice_var;
        }
        double n = static_cast<double>(n_roots);
        if (a_idx > 0) js << ",\n";
        js << "    \"" << arms[a_idx].name << "\": {"
           << "\"finite\": " << fin
           << ", \"idle_sw\": " << sum_sw
           << ", \"mean_activity\": " << (m_act / n)
           << ", \"mean_activity_diff\": " << (m_diff / n)
           << ", \"cutB\": " << (m_cutb / n)
           << ", \"pre_shift_b1_c1\": " << (m_pre / n)
           << ", \"s2_rev\": " << (m_s2r / n)
           << ", \"s2_a2c2\": " << (m_s2a / n)
           << ", \"endo_ctxA\": " << (m_ca / n)
           << ", \"endo_ctxB\": " << (m_cb / n)
           << ", \"transplant_nat\": " << (m_tr / n)
           << ", \"routine_quiet\": " << (m_rq / n)
           << ", \"hazard_speak_rate\": " << (m_hsr / n)
           << ", \"cont_f1\": " << (m_f1 / n)
           << ", \"poolg_rest_frac\": " << (m_pr / n)
           << ", \"poolg_replay_frac\": " << (m_pp / n)
           << ", \"poolg_choice_var\": " << (m_pv / n)
           << ", \"per_root\": [";
        for (size_t r_idx = 0; r_idx < n_roots; ++r_idx) {
            const auto& m = results[r_idx * n_arms + a_idx];
            if (r_idx > 0) js << ", ";
            js << "{\"root\":" << m.root
               << ",\"finite\":" << (m.finite ? 1 : 0)
               << ",\"idle_sw\":" << m.idle_sw
               << ",\"mean_activity\":" << m.mean_activity
               << ",\"mean_activity_diff\":" << m.mean_activity_diff
               << ",\"cutB\":" << m.cutB
               << ",\"pre_shift_b1_c1\":" << m.pre_shift_b1_c1
               << ",\"s2_rev\":" << m.s2_rev
               << ",\"s2_a2c2\":" << m.s2_a2c2
               << ",\"endo_ctxA\":" << m.endo_ctxA
               << ",\"endo_ctxB\":" << m.endo_ctxB
               << ",\"transplant_nat\":" << m.transplant_nat
               << ",\"routine_quiet\":" << m.routine_quiet
               << ",\"hazard_speak_rate\":" << m.hazard_speak_rate
               << ",\"cont_f1\":" << m.cont_f1
               << "}";
        }
        js << "]}";
    }
    js << "\n  }\n}\n";

    if (!out_path.empty()) {
        std::ofstream ofs(out_path);
        if (!ofs) {
            std::cerr << "Failed to write " << out_path << "\n";
            return 1;
        }
        ofs << js.str();
    } else {
        std::cout << js.str();
    }
    return 0;
}
