// SO-10 Wave 14 — Epoch 49: T=50,000-Tick Indefinite-Horizon Continuum Observatory
// Self-Organized Criticality, Structural Morphogenesis Under 5 Shifting Concept Eras,
// 85% Silence, Unsolicited Broadcasts & Mid-Life t=25,000 Byte-Exact OS Checkpointing
//
// Build (strict):
//   g++ -O3 -std=c++17 -Wall -Wextra -Werror -pthread src/so10_e49_observatory_50k.cpp -o build/so10_e49_observatory_50k
//
// Smoke:
//   ./build/so10_e49_observatory_50k --seed-start 214901 --n-seeds 2
// Holdout:
//   ./build/so10_e49_observatory_50k --seed-start 114901 --n-seeds 8 --out runs/so10_epoch_49_holdout/e49_observatory_50k_m5.json

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace so10e49 {

constexpr int N_NEURONS = 256;
constexpr int GRID_SIDE = 16;
constexpr int T_TOTAL = 50000;
constexpr int T_CKPT = 25000;
constexpr int ERA_LEN = 10000;
constexpr int N_ERAS = 5;
constexpr int N_CLUSTERS = 4;
constexpr int CLUSTER_SIZE = 48; // 4 * 48 = 192 concept-assigned neurons per era
constexpr int NOVEL_CUE_SIZE = 16;
constexpr int NOVEL_TGT_SIZE = 16;
constexpr int K_MAX_DEGREE = 28;
constexpr int N_SAMPLES = 10;

constexpr int SAMPLE_TICKS[N_SAMPLES] = {
    5000, 10000, 15000, 20000, 25000, 30000, 35000, 40000, 45000, 50000
};

enum ArmMode {
    ARM_SOC_MORPH_50K_FULL = 0,
    ARM_NO_HOMEOSTASIS_50K = 1,
    ARM_NO_STRUCTURAL_REWIRING_50K = 2,
    ARM_FAST_PRUNE_UNSTABLE_50K = 3,
    N_ARMS = 4
};

static const char* arm_name(int arm) {
    switch (arm) {
        case ARM_SOC_MORPH_50K_FULL: return "SOC_MORPH_50K_FULL";
        case ARM_NO_HOMEOSTASIS_50K: return "NO_HOMEOSTASIS_50K";
        case ARM_NO_STRUCTURAL_REWIRING_50K: return "NO_STRUCTURAL_REWIRING_50K";
        case ARM_FAST_PRUNE_UNSTABLE_50K: return "FAST_PRUNE_UNSTABLE_50K";
        default: return "UNKNOWN";
    }
}

static inline float clampf(float x, float lo, float hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

static inline uint64_t splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

struct FastRNG {
    uint64_t s;
    explicit FastRNG(uint64_t seed = 1) : s(splitmix64(seed)) {}
    inline uint64_t next_u64() {
        s = splitmix64(s);
        return s;
    }
    inline float uniform01() {
        return static_cast<float>((next_u64() >> 11) * (1.0 / 9007199254740992.0));
    }
    inline int uniform_int(int n) {
        return static_cast<int>(next_u64() % static_cast<uint64_t>(n));
    }
};

struct Synapse {
    int32_t pre;
    float w;
};

struct SampleSnapshot {
    int tick = 0;
    int era = 1;
    double sigma = 0.0;
    double mean_rate = 0.0;
    double aval_count = 0.0;
    double aval_size_mean = 0.0;
    double aval_size_max = 0.0;
    double aval_dur_mean = 0.0;
    double heavy_tail_ratio = 0.0;
    double power_law_alpha = 0.0;
    double power_law_ks = 0.0;
    double modularity_q = 0.0;
    double concept_modularity_q = 0.0;
    double clustering_c = 0.0;
    double edge_turnover = 0.0;
    double hub_top10_share = 0.0;
    double mean_degree = 0.0;
    double weight_frobenius = 0.0;
    double weight_norm_ratio = 1.0;
    double dead_neuron_frac = 0.0;
    double seize_neuron_frac = 0.0;
    double broadcast_precision = 0.0;
    int broadcast_total = 0;
    int broadcast_genuine = 0;
    bool all_finite = true;
};

struct NovelProbeResult {
    double pre = 0.0;
    double post = 0.0;
    double gain = 0.0;
};

struct RunResult {
    uint64_t seed = 0;
    int arm = 0;
    std::array<SampleSnapshot, N_SAMPLES> snapshots{};
    bool all_finite = true;
    bool weight_norm_bounded = true;
    double dead_neuron_frac = 0.0;
    double seizure_neuron_frac = 0.0;
    NovelProbeResult novel_era1{};
    NovelProbeResult novel_era3{};
    NovelProbeResult novel_era5{};
    double broadcast_precision_overall = 0.0;
    int broadcast_total_overall = 0;
    int broadcast_genuine_overall = 0;
};

static inline float toroidal_dist(float x1, float y1, float x2, float y2) {
    float dx = std::fabs(x1 - x2);
    float dy = std::fabs(y1 - y2);
    if (dx > 0.5f) dx = 1.0f - dx;
    if (dy > 0.5f) dy = 1.0f - dy;
    return std::sqrt(dx * dx + dy * dy);
}

static double compute_greedy_modularity(const std::vector<float>& A, int N) {
    std::vector<double> deg(N, 0.0);
    double two_m = 0.0;
    for (int i = 0; i < N; ++i) {
        double d = 0.0;
        for (int j = 0; j < N; ++j) d += static_cast<double>(A[i * N + j]);
        deg[i] = d;
        two_m += d;
    }
    if (two_m < 1e-12) return 0.0;

    std::vector<int> comm(N);
    for (int i = 0; i < N; ++i) comm[i] = i;
    std::vector<double> comm_tot(deg.begin(), deg.end());

    for (int pass = 0; pass < 12; ++pass) {
        bool moved = false;
        for (int i = 0; i < N; ++i) {
            int c_old = comm[i];
            double ki = deg[i];
            comm_tot[c_old] -= ki;

            std::vector<int> touched;
            std::array<double, N_NEURONS> w_to_c{};
            for (int j = 0; j < N; ++j) {
                float aij = A[i * N + j];
                if (aij > 0.0f && i != j) {
                    int cj = comm[j];
                    if (w_to_c[cj] == 0.0) touched.push_back(cj);
                    w_to_c[cj] += static_cast<double>(aij);
                }
            }
            if (std::find(touched.begin(), touched.end(), c_old) == touched.end()) {
                touched.push_back(c_old);
            }

            int best_c = c_old;
            double best_gain = -1e18;
            for (int c : touched) {
                double gain = w_to_c[c] - (ki * comm_tot[c]) / two_m;
                if (gain > best_gain + 1e-12) {
                    best_gain = gain;
                    best_c = c;
                }
            }
            comm[i] = best_c;
            comm_tot[best_c] += ki;
            if (best_c != c_old) moved = true;
        }
        if (!moved) break;
    }

    double q = 0.0;
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            if (comm[i] == comm[j]) {
                q += static_cast<double>(A[i * N + j]) - (deg[i] * deg[j]) / two_m;
            }
        }
    }
    return q / two_m;
}

static double compute_label_modularity(const std::vector<float>& A, int N, const std::vector<int>& labels) {
    std::vector<double> deg(N, 0.0);
    double two_m = 0.0;
    for (int i = 0; i < N; ++i) {
        double d = 0.0;
        for (int j = 0; j < N; ++j) d += static_cast<double>(A[i * N + j]);
        deg[i] = d;
        two_m += d;
    }
    if (two_m < 1e-12) return 0.0;
    double q = 0.0;
    for (int i = 0; i < N; ++i) {
        if (labels[i] < 0) continue;
        for (int j = 0; j < N; ++j) {
            if (labels[j] == labels[i]) {
                q += static_cast<double>(A[i * N + j]) - (deg[i] * deg[j]) / two_m;
            }
        }
    }
    return q / two_m;
}

static void compute_topology_stats(
    const std::vector<std::vector<Synapse>>& incoming,
    const std::vector<int>& cluster_label,
    double& out_q,
    double& out_cq,
    double& out_c,
    double& out_hub_top10,
    double& out_mean_deg,
    double& out_frob)
{
    const int N = N_NEURONS;
    std::vector<float> A(N * N, 0.0f);
    double frob2 = 0.0;
    int total_directed = 0;

    for (int i = 0; i < N; ++i) {
        total_directed += static_cast<int>(incoming[i].size());
        for (const auto& syn : incoming[i]) {
            frob2 += static_cast<double>(syn.w) * syn.w;
            A[i * N + syn.pre] += 0.5f * syn.w;
            A[syn.pre * N + i] += 0.5f * syn.w;
        }
    }
    out_frob = std::sqrt(frob2);
    out_mean_deg = static_cast<double>(total_directed) / static_cast<double>(N);

    out_q = compute_greedy_modularity(A, N);
    out_cq = compute_label_modularity(A, N, cluster_label);

    std::vector<std::vector<int>> adj(N);
    for (int i = 0; i < N; ++i) {
        for (int j = i + 1; j < N; ++j) {
            if (A[i * N + j] > 0.0f) {
                adj[i].push_back(j);
                adj[j].push_back(i);
            }
        }
    }

    double c_sum = 0.0;
    int c_cnt = 0;
    std::vector<int> udeg(N, 0);
    double total_udeg = 0.0;
    for (int i = 0; i < N; ++i) {
        int d = static_cast<int>(adj[i].size());
        udeg[i] = d;
        total_udeg += d;
        if (d >= 2) {
            int tri = 0;
            for (int a = 0; a < d; ++a) {
                int u = adj[i][a];
                for (int b = a + 1; b < d; ++b) {
                    int v = adj[i][b];
                    if (A[u * N + v] > 0.0f) ++tri;
                }
            }
            c_sum += static_cast<double>(2 * tri) / static_cast<double>(d * (d - 1));
            ++c_cnt;
        }
    }
    out_c = (c_cnt > 0) ? (c_sum / c_cnt) : 0.0;

    std::sort(udeg.rbegin(), udeg.rend());
    int top10 = std::max(1, N / 10);
    double top_sum = 0.0;
    for (int i = 0; i < top10; ++i) top_sum += udeg[i];
    out_hub_top10 = (total_udeg > 0.0) ? (top_sum / total_udeg) : 0.0;
}

static void build_directed_edge_bitmap(
    const std::vector<std::vector<Synapse>>& incoming,
    std::vector<uint8_t>& out_edges)
{
    out_edges.assign(N_NEURONS * N_NEURONS, 0);
    for (int i = 0; i < N_NEURONS; ++i) {
        for (const auto& s : incoming[i]) {
            out_edges[i * N_NEURONS + s.pre] = 1;
        }
    }
}

static double compute_jaccard_turnover(
    const std::vector<uint8_t>& prev_edges,
    const std::vector<uint8_t>& curr_edges)
{
    int inter_cnt = 0;
    int union_cnt = 0;
    for (size_t k = 0; k < prev_edges.size(); ++k) {
        uint8_t p = prev_edges[k];
        uint8_t c = curr_edges[k];
        if (p && c) ++inter_cnt;
        if (p || c) ++union_cnt;
    }
    if (union_cnt == 0) return 0.0;
    return 1.0 - static_cast<double>(inter_cnt) / static_cast<double>(union_cnt);
}

// Complete serializable simulation state for byte-exact OS checkpointing
struct SimState {
    uint64_t seed = 0;
    int arm = 0;
    int t_curr = 0;
    FastRNG rng{1};

    std::vector<float> pos_x;
    std::vector<float> pos_y;
    std::vector<std::vector<int>> local_inh_nbrs;
    std::vector<std::vector<Synapse>> incoming;

    std::vector<int> cluster_label;
    std::array<std::vector<int>, N_CLUSTERS> cluster_neurons;
    std::vector<int> novel_cue;
    std::vector<int> novel_tgt;
    std::vector<uint8_t> is_novel_cue;
    std::vector<uint8_t> is_novel_tgt;

    std::vector<uint8_t> s_prev;
    std::vector<uint8_t> s_curr;
    std::vector<float> rate_ema;
    std::vector<float> theta;
    std::vector<float> gain;
    std::vector<float> adapt;
    std::vector<float> coact_trace;

    std::vector<uint8_t> prev_edge_bitmap;
    double w_frob_5k = 0.0;

    int aval_active_sum = 0;
    int aval_dur = 0;
    std::vector<int> aval_sizes;
    std::vector<int> aval_durs;
    double branch_num = 0.0;
    double branch_den = 0.0;
    double win_rate_sum = 0.0;
    int win_rate_cnt = 0;

    int next_sample_idx = 0;
    int active_episode_rem = 0;
    int active_cluster = 0;
    int active_bridge_pair = -1; // -1 = single cluster, 0 = (0,1), 1 = (2,3)
    bool active_is_novel = false;
    bool prev_has_ext = false;

    int broadcast_cooldown = 0;
    std::array<float, N_CLUSTERS> cluster_habituation{};
    int win_bcast_total = 0;
    int win_bcast_genuine = 0;
    int total_bcast_all = 0;
    int total_bcast_genuine = 0;

    RunResult res;
};

template <typename T>
static void write_pod(std::ofstream& ofs, const T& val) {
    ofs.write(reinterpret_cast<const char*>(&val), sizeof(T));
}

template <typename T>
static void read_pod(std::ifstream& ifs, T& val) {
    ifs.read(reinterpret_cast<char*>(&val), sizeof(T));
}

template <typename T>
static void write_vec(std::ofstream& ofs, const std::vector<T>& v) {
    uint64_t n = v.size();
    write_pod(ofs, n);
    if (n > 0) ofs.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(n * sizeof(T)));
}

template <typename T>
static void read_vec(std::ifstream& ifs, std::vector<T>& v) {
    uint64_t n = 0;
    read_pod(ifs, n);
    v.resize(static_cast<size_t>(n));
    if (n > 0) ifs.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(n * sizeof(T)));
}

static void save_sim_state(const SimState& st, const std::string& path) {
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) throw std::runtime_error("Cannot open checkpoint for writing: " + path);
    const uint32_t magic = 0x534F4534; // "SOE4"
    write_pod(ofs, magic);
    write_pod(ofs, st.seed);
    write_pod(ofs, st.arm);
    write_pod(ofs, st.t_curr);
    write_pod(ofs, st.rng.s);

    write_vec(ofs, st.pos_x);
    write_vec(ofs, st.pos_y);
    for (int i = 0; i < N_NEURONS; ++i) write_vec(ofs, st.local_inh_nbrs[i]);
    for (int i = 0; i < N_NEURONS; ++i) write_vec(ofs, st.incoming[i]);

    write_vec(ofs, st.cluster_label);
    for (int c = 0; c < N_CLUSTERS; ++c) write_vec(ofs, st.cluster_neurons[c]);
    write_vec(ofs, st.novel_cue);
    write_vec(ofs, st.novel_tgt);
    write_vec(ofs, st.is_novel_cue);
    write_vec(ofs, st.is_novel_tgt);

    write_vec(ofs, st.s_prev);
    write_vec(ofs, st.s_curr);
    write_vec(ofs, st.rate_ema);
    write_vec(ofs, st.theta);
    write_vec(ofs, st.gain);
    write_vec(ofs, st.adapt);
    write_vec(ofs, st.coact_trace);

    write_vec(ofs, st.prev_edge_bitmap);
    write_pod(ofs, st.w_frob_5k);

    write_pod(ofs, st.aval_active_sum);
    write_pod(ofs, st.aval_dur);
    write_vec(ofs, st.aval_sizes);
    write_vec(ofs, st.aval_durs);
    write_pod(ofs, st.branch_num);
    write_pod(ofs, st.branch_den);
    write_pod(ofs, st.win_rate_sum);
    write_pod(ofs, st.win_rate_cnt);

    write_pod(ofs, st.next_sample_idx);
    write_pod(ofs, st.active_episode_rem);
    write_pod(ofs, st.active_cluster);
    write_pod(ofs, st.active_bridge_pair);
    write_pod(ofs, st.active_is_novel);
    write_pod(ofs, st.prev_has_ext);

    write_pod(ofs, st.broadcast_cooldown);
    write_pod(ofs, st.cluster_habituation);
    write_pod(ofs, st.win_bcast_total);
    write_pod(ofs, st.win_bcast_genuine);
    write_pod(ofs, st.total_bcast_all);
    write_pod(ofs, st.total_bcast_genuine);

    write_pod(ofs, st.res);
}

static SimState load_sim_state(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) throw std::runtime_error("Cannot open checkpoint for reading: " + path);
    uint32_t magic = 0;
    read_pod(ifs, magic);
    if (magic != 0x534F4534) throw std::runtime_error("Invalid checkpoint magic");

    SimState st;
    read_pod(ifs, st.seed);
    read_pod(ifs, st.arm);
    read_pod(ifs, st.t_curr);
    read_pod(ifs, st.rng.s);

    read_vec(ifs, st.pos_x);
    read_vec(ifs, st.pos_y);
    st.local_inh_nbrs.resize(N_NEURONS);
    for (int i = 0; i < N_NEURONS; ++i) read_vec(ifs, st.local_inh_nbrs[i]);
    st.incoming.resize(N_NEURONS);
    for (int i = 0; i < N_NEURONS; ++i) read_vec(ifs, st.incoming[i]);

    read_vec(ifs, st.cluster_label);
    for (int c = 0; c < N_CLUSTERS; ++c) read_vec(ifs, st.cluster_neurons[c]);
    read_vec(ifs, st.novel_cue);
    read_vec(ifs, st.novel_tgt);
    read_vec(ifs, st.is_novel_cue);
    read_vec(ifs, st.is_novel_tgt);

    read_vec(ifs, st.s_prev);
    read_vec(ifs, st.s_curr);
    read_vec(ifs, st.rate_ema);
    read_vec(ifs, st.theta);
    read_vec(ifs, st.gain);
    read_vec(ifs, st.adapt);
    read_vec(ifs, st.coact_trace);

    read_vec(ifs, st.prev_edge_bitmap);
    read_pod(ifs, st.w_frob_5k);

    read_pod(ifs, st.aval_active_sum);
    read_pod(ifs, st.aval_dur);
    read_vec(ifs, st.aval_sizes);
    read_vec(ifs, st.aval_durs);
    read_pod(ifs, st.branch_num);
    read_pod(ifs, st.branch_den);
    read_pod(ifs, st.win_rate_sum);
    read_pod(ifs, st.win_rate_cnt);

    read_pod(ifs, st.next_sample_idx);
    read_pod(ifs, st.active_episode_rem);
    read_pod(ifs, st.active_cluster);
    read_pod(ifs, st.active_bridge_pair);
    read_pod(ifs, st.active_is_novel);
    read_pod(ifs, st.prev_has_ext);

    read_pod(ifs, st.broadcast_cooldown);
    read_pod(ifs, st.cluster_habituation);
    read_pod(ifs, st.win_bcast_total);
    read_pod(ifs, st.win_bcast_genuine);
    read_pod(ifs, st.total_bcast_all);
    read_pod(ifs, st.total_bcast_genuine);

    read_pod(ifs, st.res);
    return st;
}

static void assign_era_concepts(SimState& st) {
    std::vector<int> perm(N_NEURONS);
    std::iota(perm.begin(), perm.end(), 0);
    for (int i = N_NEURONS - 1; i > 0; --i) {
        int j = st.rng.uniform_int(i + 1);
        std::swap(perm[i], perm[j]);
    }
    st.cluster_label.assign(N_NEURONS, -1);
    for (int c = 0; c < N_CLUSTERS; ++c) {
        st.cluster_neurons[c].clear();
        for (int k = 0; k < CLUSTER_SIZE; ++k) {
            int u = perm[c * CLUSTER_SIZE + k];
            st.cluster_label[u] = c;
            st.cluster_neurons[c].push_back(u);
        }
    }
    st.novel_cue.clear();
    st.novel_tgt.clear();
    st.is_novel_cue.assign(N_NEURONS, 0);
    st.is_novel_tgt.assign(N_NEURONS, 0);
    for (int k = 0; k < NOVEL_CUE_SIZE; ++k) {
        int u = perm[N_CLUSTERS * CLUSTER_SIZE + k];
        st.novel_cue.push_back(u);
        st.is_novel_cue[u] = 1;
    }
    for (int k = 0; k < NOVEL_TGT_SIZE; ++k) {
        int u = perm[N_CLUSTERS * CLUSTER_SIZE + NOVEL_CUE_SIZE + k];
        st.novel_tgt.push_back(u);
        st.is_novel_tgt[u] = 1;
    }
}

static SimState init_sim_state(uint64_t seed, int arm) {
    SimState st;
    st.seed = seed;
    st.arm = arm;
    st.t_curr = 0;
    st.rng = FastRNG(seed ^ (static_cast<uint64_t>(arm) * 0x9E3779B97F4A7C15ULL));
    st.res.seed = seed;
    st.res.arm = arm;

    st.pos_x.resize(N_NEURONS);
    st.pos_y.resize(N_NEURONS);
    for (int gy = 0; gy < GRID_SIDE; ++gy) {
        for (int gx = 0; gx < GRID_SIDE; ++gx) {
            int idx = gy * GRID_SIDE + gx;
            float jx = (st.rng.uniform01() - 0.5f) * 0.03f;
            float jy = (st.rng.uniform01() - 0.5f) * 0.03f;
            st.pos_x[idx] = std::fmod(1.0f + (gx + 0.5f) / GRID_SIDE + jx, 1.0f);
            st.pos_y[idx] = std::fmod(1.0f + (gy + 0.5f) / GRID_SIDE + jy, 1.0f);
        }
    }

    assign_era_concepts(st);

    st.incoming.resize(N_NEURONS);
    for (int i = 0; i < N_NEURONS; ++i) {
        for (int j = 0; j < N_NEURONS; ++j) {
            if (i == j) continue;
            float d = toroidal_dist(st.pos_x[i], st.pos_y[i], st.pos_x[j], st.pos_y[j]);
            float p_loc = std::exp(-(d * d) / (2.0f * 0.095f * 0.095f));
            if (st.rng.uniform01() < p_loc * 0.65f || st.rng.uniform01() < 0.016f) {
                float w0 = 0.14f + 0.06f * st.rng.uniform01();
                st.incoming[i].push_back({j, w0});
            }
        }
        if (static_cast<int>(st.incoming[i].size()) > K_MAX_DEGREE) {
            st.incoming[i].resize(K_MAX_DEGREE);
        }
    }
    build_directed_edge_bitmap(st.incoming, st.prev_edge_bitmap);

    st.local_inh_nbrs.resize(N_NEURONS);
    for (int i = 0; i < N_NEURONS; ++i) {
        for (int j = 0; j < N_NEURONS; ++j) {
            if (i == j) continue;
            if (toroidal_dist(st.pos_x[i], st.pos_y[i], st.pos_x[j], st.pos_y[j]) < 0.14f) {
                st.local_inh_nbrs[i].push_back(j);
            }
        }
    }

    float init_gain = 1.0f;
    float init_theta = 0.55f;
    st.s_prev.assign(N_NEURONS, 0);
    st.s_curr.assign(N_NEURONS, 0);
    st.rate_ema.assign(N_NEURONS, 0.03f);
    st.theta.assign(N_NEURONS, init_theta);
    st.gain.assign(N_NEURONS, init_gain);
    st.adapt.assign(N_NEURONS, 0.0f);
    st.coact_trace.assign(N_NEURONS, 0.0f);
    return st;
}

static double run_probe_novel(const SimState& st) {
    const float gamma_adapt = 0.80f;
    const float delta_adapt = 0.28f;
    const float inh_strength = 0.18f;

    double tgt_sum = 0.0;
    double oth_sum = 0.0;
    const int n_trials = 8;
    for (int tr = 0; tr < n_trials; ++tr) {
        std::vector<uint8_t> ps_prev(N_NEURONS, 0), ps_curr(N_NEURONS, 0);
        std::vector<float> padapt(N_NEURONS, 0.0f);
        for (int step = 0; step < 3; ++step) {
            for (int i = 0; i < N_NEURONS; ++i) {
                double exc = 0.0;
                for (const auto& syn : st.incoming[i]) {
                    if (ps_prev[syn.pre]) exc += syn.w;
                }
                double inh = 0.0;
                if (!st.local_inh_nbrs[i].empty()) {
                    int cnt = 0;
                    for (int j : st.local_inh_nbrs[i]) cnt += ps_prev[j];
                    inh = inh_strength * (static_cast<double>(cnt) / st.local_inh_nbrs[i].size());
                }
                float ext = (step == 0 && st.is_novel_cue[i]) ? 1.2f : 0.0f;
                double h = static_cast<double>(st.gain[i]) * exc - inh - padapt[i] + ext;
                ps_curr[i] = (h > st.theta[i]) ? 1 : 0;
            }
            for (int i = 0; i < N_NEURONS; ++i) {
                padapt[i] = gamma_adapt * padapt[i] + delta_adapt * ps_curr[i];
                if (step >= 1) {
                    if (st.is_novel_tgt[i]) tgt_sum += ps_curr[i];
                    else if (!st.is_novel_cue[i]) oth_sum += ps_curr[i];
                }
            }
            ps_prev.swap(ps_curr);
        }
    }
    double tgt_mean = tgt_sum / (n_trials * 2.0 * NOVEL_TGT_SIZE);
    double oth_mean = oth_sum / (n_trials * 2.0 * (N_NEURONS - NOVEL_CUE_SIZE - NOVEL_TGT_SIZE));
    return tgt_mean - oth_mean;
}

static void step_simulation(SimState& st, int t_end) {
    const bool use_homeostasis = (st.arm == ARM_SOC_MORPH_50K_FULL ||
                                  st.arm == ARM_NO_STRUCTURAL_REWIRING_50K ||
                                  st.arm == ARM_FAST_PRUNE_UNSTABLE_50K);
    const bool use_hebbian = (st.arm != ARM_NO_STRUCTURAL_REWIRING_50K);
    const bool use_rewiring = (st.arm == ARM_SOC_MORPH_50K_FULL ||
                               st.arm == ARM_NO_HOMEOSTASIS_50K ||
                               st.arm == ARM_FAST_PRUNE_UNSTABLE_50K);

    const float r_target = 0.035f;
    const float alpha_r = 0.012f;
    const float eta_theta = (st.arm == ARM_FAST_PRUNE_UNSTABLE_50K) ? 0.005f : 0.06f;
    const float eta_gain = (st.arm == ARM_FAST_PRUNE_UNSTABLE_50K) ? 0.005f : 0.06f;
    const float gamma_adapt = 0.80f;
    const float delta_adapt = 0.28f;
    const float inh_strength = 0.18f;
    const float p_seed = 0.0018f;

    const float eta_hebb = 0.065f;
    const float weight_decay = (st.arm == ARM_FAST_PRUNE_UNSTABLE_50K) ? 0.0065f : 0.0018f;
    const float w_max = 0.55f;
    const float w_prune = (st.arm == ARM_FAST_PRUNE_UNSTABLE_50K) ? 0.145f : 0.035f;
    const float w_sprout = (st.arm == ARM_FAST_PRUNE_UNSTABLE_50K) ? 0.11f : 0.16f;
    const int rewire_period = (st.arm == ARM_FAST_PRUNE_UNSTABLE_50K) ? 10 : 20;

    for (int t = st.t_curr + 1; t <= t_end; ++t) {
        // Era transitions at t = 10001, 20001, 30001, 40001
        if (t > 1 && ((t - 1) % ERA_LEN == 0)) {
            assign_era_concepts(st);
            st.cluster_habituation.fill(0.0f);
            st.active_episode_rem = 0;
        }

        // Novel association pre-probes at t=8000 (Era 1), 28000 (Era 3), 48000 (Era 5)
        if (t == 8000) st.res.novel_era1.pre = run_probe_novel(st);
        if (t == 28000) st.res.novel_era3.pre = run_probe_novel(st);
        if (t == 48000) st.res.novel_era5.pre = run_probe_novel(st);

        const int t_in_era = ((t - 1) % ERA_LEN) + 1; // 1..10000
        const int era_idx = (t - 1) / ERA_LEN + 1;     // 1..5
        const bool in_novel_window = ((era_idx == 1 || era_idx == 3 || era_idx == 5) && t_in_era > 8000);

        // External input x_t (85% complete silence!)
        bool has_ext = false;
        std::array<float, N_NEURONS> ext_in{};
        if (st.active_episode_rem == 0) {
            // 3-tick episode with p=0.0588 -> ~15% active ticks, 85% complete silence
            if (st.rng.uniform01() < 0.0588f) {
                st.active_episode_rem = 3;
                if (in_novel_window && st.rng.uniform01() < 0.50f) {
                    st.active_is_novel = true;
                    st.active_bridge_pair = -1;
                } else {
                    st.active_is_novel = false;
                    if (st.rng.uniform01() < 0.35f) {
                        // Era bridge pair episode: (0,1) or (2,3)
                        st.active_bridge_pair = st.rng.uniform_int(2);
                        st.active_cluster = st.active_bridge_pair * 2;
                    } else {
                        st.active_bridge_pair = -1;
                        st.active_cluster = st.rng.uniform_int(N_CLUSTERS);
                    }
                }
            }
        }
        if (st.active_episode_rem > 0) {
            has_ext = true;
            if (st.active_is_novel) {
                if (st.active_episode_rem == 3) {
                    for (int u : st.novel_cue) ext_in[u] = 1.25f;
                } else if (st.active_episode_rem == 2) {
                    for (int u : st.novel_tgt) ext_in[u] = 1.25f;
                }
            } else if (st.active_bridge_pair >= 0) {
                int c0 = st.active_bridge_pair * 2;
                int c1 = c0 + 1;
                if (st.active_episode_rem >= 2) {
                    for (int u : st.cluster_neurons[c0]) {
                        if (st.rng.uniform01() < 0.72f) ext_in[u] = 1.15f;
                    }
                }
                if (st.active_episode_rem <= 2) {
                    for (int u : st.cluster_neurons[c1]) {
                        if (st.rng.uniform01() < 0.72f) ext_in[u] = 1.15f;
                    }
                }
            } else {
                for (int u : st.cluster_neurons[st.active_cluster]) {
                    if (st.rng.uniform01() < 0.80f) ext_in[u] = 1.15f;
                }
            }
            --st.active_episode_rem;
        }

        // Neural update
        int a_prev = 0;
        int a_curr = 0;
        for (int i = 0; i < N_NEURONS; ++i) a_prev += st.s_prev[i];

        const float p_spont_now = (a_prev == 0) ? p_seed : 0.0f;

        for (int i = 0; i < N_NEURONS; ++i) {
            double exc = 0.0;
            for (const auto& syn : st.incoming[i]) {
                if (st.s_prev[syn.pre]) exc += syn.w;
            }
            double inh = 0.0;
            if (!st.local_inh_nbrs[i].empty()) {
                int cnt = 0;
                for (int j : st.local_inh_nbrs[i]) cnt += st.s_prev[j];
                inh = inh_strength * (static_cast<double>(cnt) / st.local_inh_nbrs[i].size());
            }
            double h = static_cast<double>(st.gain[i]) * exc - inh - st.adapt[i] + ext_in[i];
            if (!std::isfinite(h)) st.res.all_finite = false;

            uint8_t fired = (h > st.theta[i] || st.rng.uniform01() < p_spont_now) ? 1 : 0;
            st.s_curr[i] = fired;
            a_curr += fired;
        }

        // Local homeostasis, adaptation, and Hebbian plasticity
        for (int i = 0; i < N_NEURONS; ++i) {
            float si = static_cast<float>(st.s_curr[i]);
            st.adapt[i] = gamma_adapt * st.adapt[i] + delta_adapt * si;
            st.rate_ema[i] = (1.0f - alpha_r) * st.rate_ema[i] + alpha_r * si;
            st.coact_trace[i] = 0.94f * st.coact_trace[i] + 0.50f * si;

            if (use_homeostasis) {
                st.theta[i] = clampf(st.theta[i] + eta_theta * (st.rate_ema[i] - r_target), 0.12f, 1.80f);
                st.gain[i] = clampf(st.gain[i] * (1.0f + eta_gain * (r_target - st.rate_ema[i])), 0.25f, 4.50f);
            }

            if (use_hebbian) {
                double w_sum = 0.0;
                for (auto& syn : st.incoming[i]) {
                    if (st.s_curr[i] && st.s_prev[syn.pre]) {
                        syn.w += eta_hebb * (1.0f - syn.w / w_max);
                    }
                    syn.w *= (1.0f - weight_decay);
                    syn.w = clampf(syn.w, 0.0f, w_max);
                    if (!std::isfinite(syn.w)) st.res.all_finite = false;
                    w_sum += syn.w;
                }
                const double w_budget = 5.0;
                if (w_sum > w_budget) {
                    float scale = static_cast<float>(w_budget / w_sum);
                    for (auto& syn : st.incoming[i]) syn.w *= scale;
                }
            }

            if (!std::isfinite(st.theta[i]) || !std::isfinite(st.gain[i]) ||
                !std::isfinite(st.rate_ema[i]) || !std::isfinite(st.adapt[i]) ||
                !std::isfinite(st.coact_trace[i])) {
                st.res.all_finite = false;
            }
        }

        // Structural plasticity: pruning + activity-dependent synaptogenesis
        if (use_rewiring && (t % rewire_period == 0)) {
            for (int i = 0; i < N_NEURONS; ++i) {
                auto& inc = st.incoming[i];
                inc.erase(std::remove_if(inc.begin(), inc.end(),
                    [&](const Synapse& s) { return s.w < w_prune; }), inc.end());

                bool low_deg = (static_cast<int>(inc.size()) < 4);
                if (static_cast<int>(inc.size()) < K_MAX_DEGREE && (st.coact_trace[i] > 0.20f || low_deg)) {
                    int best_j = -1;
                    float best_score = -1.0f;
                    for (int probe = 0; probe < 18; ++probe) {
                        int j = st.rng.uniform_int(N_NEURONS);
                        if (j == i) continue;
                        bool exists = false;
                        for (const auto& s : inc) {
                            if (s.pre == j) { exists = true; break; }
                        }
                        if (exists) continue;
                        float score = st.coact_trace[j];
                        if (score > best_score) {
                            best_score = score;
                            best_j = j;
                        }
                    }
                    if (best_j >= 0 && (best_score > 0.20f || low_deg || st.rng.uniform01() < 0.08f)) {
                        inc.push_back({best_j, w_sprout});
                    }
                }
            }
        }

        // Unsolicited internal broadcast ignition during silent stretches
        if (st.broadcast_cooldown > 0) --st.broadcast_cooldown;
        for (int c = 0; c < N_CLUSTERS; ++c) st.cluster_habituation[c] *= 0.96f;

        if (!has_ext && !st.prev_has_ext && st.broadcast_cooldown == 0 && a_curr >= 16 && a_curr <= 128) {
            // Measure cluster-level co-activation across silent cascade (prev + curr tick)
            std::array<int, N_CLUSTERS> c_act{};
            for (int i = 0; i < N_NEURONS; ++i) {
                if ((st.s_curr[i] || st.s_prev[i]) && st.cluster_label[i] >= 0) {
                    ++c_act[st.cluster_label[i]];
                }
            }
            // Check if two clusters co-ignite above threshold (bridge crystallization)
            std::array<std::pair<double, int>, N_CLUSTERS> ranked;
            for (int c = 0; c < N_CLUSTERS; ++c) {
                double frac = static_cast<double>(c_act[c]) / CLUSTER_SIZE;
                double eff = frac * (1.0 - 0.5 * st.cluster_habituation[c]);
                ranked[c] = {eff, c};
            }
            std::sort(ranked.rbegin(), ranked.rend());
            if (ranked[0].first >= 0.16 && ranked[1].first >= 0.14) {
                int cA = ranked[0].second;
                int cB = ranked[1].second;
                bool is_bridge = ((cA == 0 && cB == 1) || (cA == 1 && cB == 0) ||
                                  (cA == 2 && cB == 3) || (cA == 3 && cB == 2));
                ++st.win_bcast_total;
                ++st.total_bcast_all;
                if (is_bridge) {
                    ++st.win_bcast_genuine;
                    ++st.total_bcast_genuine;
                }
                st.cluster_habituation[cA] = clampf(st.cluster_habituation[cA] + 0.6f, 0.0f, 1.0f);
                st.cluster_habituation[cB] = clampf(st.cluster_habituation[cB] + 0.6f, 0.0f, 1.0f);
                st.broadcast_cooldown = 25;
            }
        }

        // Track silent avalanches in the 1000-tick window before each sample tick
        int next_t = SAMPLE_TICKS[st.next_sample_idx];
        if (t > next_t - 1000 && t <= next_t) {
            st.win_rate_sum += static_cast<double>(a_curr) / N_NEURONS;
            ++st.win_rate_cnt;

            if (!has_ext && !st.prev_has_ext) {
                if (a_prev > 0) {
                    st.branch_num += static_cast<double>(a_curr);
                    st.branch_den += static_cast<double>(a_prev);
                }
                if (a_curr > 0) {
                    st.aval_active_sum += a_curr;
                    ++st.aval_dur;
                } else if (st.aval_active_sum > 0) {
                    st.aval_sizes.push_back(st.aval_active_sum);
                    st.aval_durs.push_back(st.aval_dur);
                    st.aval_active_sum = 0;
                    st.aval_dur = 0;
                }
            } else {
                if (st.aval_active_sum > 0) {
                    st.aval_sizes.push_back(st.aval_active_sum);
                    st.aval_durs.push_back(st.aval_dur);
                    st.aval_active_sum = 0;
                    st.aval_dur = 0;
                }
            }
        }
        st.prev_has_ext = has_ext;

        if (t == next_t) {
            if (st.aval_active_sum > 0) {
                st.aval_sizes.push_back(st.aval_active_sum);
                st.aval_durs.push_back(st.aval_dur);
                st.aval_active_sum = 0;
                st.aval_dur = 0;
            }
            SampleSnapshot snap;
            snap.tick = t;
            snap.era = era_idx;
            snap.sigma = (st.branch_den > 0.0) ? (st.branch_num / st.branch_den) : 0.0;
            snap.mean_rate = (st.win_rate_cnt > 0) ? (st.win_rate_sum / st.win_rate_cnt) : 0.0;
            snap.aval_count = static_cast<double>(st.aval_sizes.size());
            if (!st.aval_sizes.empty()) {
                double s_sum = 0.0, d_sum = 0.0;
                int s_max = 0;
                int n_ge2 = 0, n_ge10 = 0;
                double log_sum = 0.0;
                std::vector<int> s_ge2;
                for (size_t k = 0; k < st.aval_sizes.size(); ++k) {
                    int sz = st.aval_sizes[k];
                    s_sum += sz;
                    d_sum += st.aval_durs[k];
                    if (sz > s_max) s_max = sz;
                    if (sz >= 2) {
                        ++n_ge2;
                        s_ge2.push_back(sz);
                        log_sum += std::log(static_cast<double>(sz) / 1.5);
                    }
                    if (sz >= 10) ++n_ge10;
                }
                snap.aval_size_mean = s_sum / st.aval_sizes.size();
                snap.aval_size_max = static_cast<double>(s_max);
                snap.aval_dur_mean = d_sum / st.aval_durs.size();
                snap.heavy_tail_ratio = (n_ge2 > 0) ? (static_cast<double>(n_ge10) / n_ge2) : 0.0;
                if (n_ge2 >= 5 && log_sum > 1e-9) {
                    double alpha = 1.0 + static_cast<double>(n_ge2) / log_sum;
                    snap.power_law_alpha = alpha;
                    std::sort(s_ge2.begin(), s_ge2.end());
                    double ks = 0.0;
                    for (size_t k = 0; k < s_ge2.size(); ++k) {
                        double emp = static_cast<double>(k + 1) / s_ge2.size();
                        double theo = 1.0 - std::pow(static_cast<double>(s_ge2[k]) / 1.5, -(alpha - 1.0));
                        ks = std::max(ks, std::fabs(emp - theo));
                    }
                    snap.power_law_ks = ks;
                }
            }

            compute_topology_stats(
                st.incoming, st.cluster_label,
                snap.modularity_q, snap.concept_modularity_q,
                snap.clustering_c, snap.hub_top10_share,
                snap.mean_degree, snap.weight_frobenius);

            std::vector<uint8_t> curr_edges;
            build_directed_edge_bitmap(st.incoming, curr_edges);
            snap.edge_turnover = compute_jaccard_turnover(st.prev_edge_bitmap, curr_edges);
            st.prev_edge_bitmap.swap(curr_edges);

            if (t == 5000) st.w_frob_5k = snap.weight_frobenius;
            snap.weight_norm_ratio = (st.w_frob_5k > 1e-9) ? (snap.weight_frobenius / st.w_frob_5k) : 1.0;

            if (snap.weight_frobenius > 100.0 || !std::isfinite(snap.weight_frobenius)) {
                st.res.weight_norm_bounded = false;
            }

            int n_dead = 0, n_seize = 0;
            for (int i = 0; i < N_NEURONS; ++i) {
                if (st.rate_ema[i] < 1e-4f) ++n_dead;
                if (st.rate_ema[i] > 0.75f) ++n_seize;
            }
            snap.dead_neuron_frac = static_cast<double>(n_dead) / N_NEURONS;
            snap.seize_neuron_frac = static_cast<double>(n_seize) / N_NEURONS;
            snap.broadcast_total = st.win_bcast_total;
            snap.broadcast_genuine = st.win_bcast_genuine;
            snap.broadcast_precision = (st.win_bcast_total > 0)
                ? static_cast<double>(st.win_bcast_genuine) / st.win_bcast_total : 0.0;
            snap.all_finite = st.res.all_finite &&
                std::isfinite(snap.sigma) && std::isfinite(snap.power_law_alpha) &&
                std::isfinite(snap.modularity_q) && std::isfinite(snap.concept_modularity_q) &&
                std::isfinite(snap.weight_frobenius);

            st.res.snapshots[st.next_sample_idx] = snap;

            st.aval_sizes.clear();
            st.aval_durs.clear();
            st.branch_num = 0.0;
            st.branch_den = 0.0;
            st.win_rate_sum = 0.0;
            st.win_rate_cnt = 0;
            st.win_bcast_total = 0;
            st.win_bcast_genuine = 0;
            if (st.next_sample_idx < N_SAMPLES - 1) ++st.next_sample_idx;
        }

        // Novel association post-probes at end of Era 1 (10k), Era 3 (30k), Era 5 (50k)
        if (t == 10000) {
            st.res.novel_era1.post = run_probe_novel(st);
            st.res.novel_era1.gain = st.res.novel_era1.post - st.res.novel_era1.pre;
        }
        if (t == 30000) {
            st.res.novel_era3.post = run_probe_novel(st);
            st.res.novel_era3.gain = st.res.novel_era3.post - st.res.novel_era3.pre;
        }
        if (t == 50000) {
            st.res.novel_era5.post = run_probe_novel(st);
            st.res.novel_era5.gain = st.res.novel_era5.post - st.res.novel_era5.pre;
        }

        st.s_prev.swap(st.s_curr);
        st.t_curr = t;
    }

    if (t_end == T_TOTAL) {
        int n_dead = 0, n_seize = 0;
        for (int i = 0; i < N_NEURONS; ++i) {
            if (st.rate_ema[i] < 1e-4f) ++n_dead;
            if (st.rate_ema[i] > 0.75f) ++n_seize;
        }
        st.res.dead_neuron_frac = static_cast<double>(n_dead) / N_NEURONS;
        st.res.seizure_neuron_frac = static_cast<double>(n_seize) / N_NEURONS;
        st.res.broadcast_total_overall = st.total_bcast_all;
        st.res.broadcast_genuine_overall = st.total_bcast_genuine;
        st.res.broadcast_precision_overall = (st.total_bcast_all > 0)
            ? static_cast<double>(st.total_bcast_genuine) / st.total_bcast_all : 0.0;
    }
}

static RunResult run_single(uint64_t seed, int arm) {
    SimState st = init_sim_state(seed, arm);
    step_simulation(st, T_TOTAL);
    return st.res;
}

static double compare_sim_states(const SimState& a, const SimState& b) {
    double max_diff = 0.0;
    auto upd = [&](double d) {
        if (!std::isfinite(d)) { max_diff = 1e9; return; }
        if (d > max_diff) max_diff = d;
    };
    if (a.t_curr != b.t_curr || a.rng.s != b.rng.s) upd(1.0);
    for (int i = 0; i < N_NEURONS; ++i) {
        upd(std::fabs(static_cast<double>(a.theta[i]) - b.theta[i]));
        upd(std::fabs(static_cast<double>(a.gain[i]) - b.gain[i]));
        upd(std::fabs(static_cast<double>(a.rate_ema[i]) - b.rate_ema[i]));
        upd(std::fabs(static_cast<double>(a.adapt[i]) - b.adapt[i]));
        upd(std::fabs(static_cast<double>(a.coact_trace[i]) - b.coact_trace[i]));
        if (a.s_prev[i] != b.s_prev[i] || a.s_curr[i] != b.s_curr[i]) upd(1.0);
        if (a.incoming[i].size() != b.incoming[i].size()) {
            upd(1.0);
        } else {
            for (size_t k = 0; k < a.incoming[i].size(); ++k) {
                if (a.incoming[i][k].pre != b.incoming[i][k].pre) upd(1.0);
                upd(std::fabs(static_cast<double>(a.incoming[i][k].w) - b.incoming[i][k].w));
            }
        }
    }
    for (int s = 0; s < N_SAMPLES; ++s) {
        upd(std::fabs(a.res.snapshots[s].sigma - b.res.snapshots[s].sigma));
        upd(std::fabs(a.res.snapshots[s].modularity_q - b.res.snapshots[s].modularity_q));
        upd(std::fabs(a.res.snapshots[s].concept_modularity_q - b.res.snapshots[s].concept_modularity_q));
        upd(std::fabs(a.res.snapshots[s].weight_frobenius - b.res.snapshots[s].weight_frobenius));
        upd(std::fabs(a.res.snapshots[s].broadcast_precision - b.res.snapshots[s].broadcast_precision));
    }
    upd(std::fabs(a.res.novel_era5.gain - b.res.novel_era5.gain));
    return max_diff;
}

} // namespace so10e49

static void mean_sd(const std::vector<double>& v, double& m, double& sd) {
    if (v.empty()) { m = 0.0; sd = 0.0; return; }
    double s = 0.0;
    for (double x : v) s += x;
    m = s / v.size();
    double sq = 0.0;
    for (double x : v) sq += (x - m) * (x - m);
    sd = (v.size() > 1) ? std::sqrt(sq / (v.size() - 1)) : 0.0;
}

int main(int argc, char** argv) {
    uint64_t seed_start = 214901;
    int n_seeds = 2;
    std::string out_path;
    std::string resume_ckpt_path;
    std::string out_state_path;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--seed-start") == 0 && i + 1 < argc) {
            seed_start = std::stoull(argv[++i]);
        } else if (std::strcmp(argv[i], "--n-seeds") == 0 && i + 1 < argc) {
            n_seeds = std::stoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--out") == 0 && i + 1 < argc) {
            out_path = argv[++i];
        } else if (std::strcmp(argv[i], "--resume-ckpt") == 0 && i + 1 < argc) {
            resume_ckpt_path = argv[++i];
        } else if (std::strcmp(argv[i], "--out-state") == 0 && i + 1 < argc) {
            out_state_path = argv[++i];
        }
    }

    // Separate OS child process mode for t=25,000 -> t=50,000 checkpoint verification
    if (!resume_ckpt_path.empty()) {
        so10e49::SimState st = so10e49::load_sim_state(resume_ckpt_path);
        so10e49::step_simulation(st, so10e49::T_TOTAL);
        if (out_state_path.empty()) {
            std::cerr << "--out-state is required with --resume-ckpt\n";
            return 1;
        }
        so10e49::save_sim_state(st, out_state_path);
        return 0;
    }

    auto t0 = std::chrono::steady_clock::now();

    // 1. Run all (arm, seed) jobs in parallel using std::thread
    const int total_jobs = so10e49::N_ARMS * n_seeds;
    std::vector<so10e49::RunResult> results(total_jobs);
    unsigned int hw_threads = std::thread::hardware_concurrency();
    if (hw_threads == 0) hw_threads = 8;
    int n_workers = std::min<int>(total_jobs, static_cast<int>(hw_threads));

    std::vector<std::thread> threads;
    std::atomic<int> next_job{0};
    for (int w = 0; w < n_workers; ++w) {
        threads.emplace_back([&]() {
            while (true) {
                int job = next_job.fetch_add(1);
                if (job >= total_jobs) break;
                int arm = job / n_seeds;
                int r = job % n_seeds;
                results[job] = so10e49::run_single(seed_start + static_cast<uint64_t>(r), arm);
            }
        });
    }
    for (auto& th : threads) th.join();

    // 2. Separate-OS-process byte-exact checkpointing at t=25,000 (2 seeds)
    const int ckpt_seeds = std::min(2, n_seeds);
    double max_ckpt_diff = 0.0;
    std::vector<double> ckpt_diffs;
    for (int r = 0; r < ckpt_seeds; ++r) {
        uint64_t sd = seed_start + static_cast<uint64_t>(r);
        so10e49::SimState st_split = so10e49::init_sim_state(sd, so10e49::ARM_SOC_MORPH_50K_FULL);
        so10e49::step_simulation(st_split, so10e49::T_CKPT);

        std::string ckpt_file = "/tmp/so10_e49_ckpt_" + std::to_string(sd) + ".bin";
        std::string child_file = "/tmp/so10_e49_child_" + std::to_string(sd) + ".bin";
        so10e49::save_sim_state(st_split, ckpt_file);

        // Reference continues in-process
        so10e49::step_simulation(st_split, so10e49::T_TOTAL);

        // Child OS process resumes from t=25,000 checkpoint
        std::string cmd = std::string(argv[0]) + " --resume-ckpt " + ckpt_file + " --out-state " + child_file;
        int rc = std::system(cmd.c_str());
        if (rc != 0) {
            std::cerr << "Child checkpoint process failed with rc=" << rc << "\n";
            return 1;
        }
        so10e49::SimState st_child = so10e49::load_sim_state(child_file);
        double d = so10e49::compare_sim_states(st_split, st_child);
        ckpt_diffs.push_back(d);
        if (d > max_ckpt_diff) max_ckpt_diff = d;

        std::filesystem::remove(ckpt_file);
        std::filesystem::remove(child_file);
    }

    auto t1 = std::chrono::steady_clock::now();
    double wall_sec = std::chrono::duration<double>(t1 - t0).count();

    std::printf("SO-10 Wave 14 — Epoch 49: T=%d Continuum Observatory (n=%d, seeds=%llu..%llu, threads=%d, wall=%.2fs)\n",
                so10e49::T_TOTAL, n_seeds,
                static_cast<unsigned long long>(seed_start),
                static_cast<unsigned long long>(seed_start + n_seeds - 1),
                n_workers, wall_sec);
    std::printf("Checkpoint verification (t=%d -> %d, %d seeds, separate OS process): max_diff=%.8f\n",
                so10e49::T_CKPT, so10e49::T_TOTAL, ckpt_seeds, max_ckpt_diff);

    std::ostringstream js;
    js << std::fixed << std::setprecision(6);
    js << "{\n";
    js << "  \"experiment\": \"so10_e49_observatory_50k\",\n";
    js << "  \"t_total\": " << so10e49::T_TOTAL << ",\n";
    js << "  \"n_neurons\": " << so10e49::N_NEURONS << ",\n";
    js << "  \"n_eras\": " << so10e49::N_ERAS << ",\n";
    js << "  \"era_len\": " << so10e49::ERA_LEN << ",\n";
    js << "  \"n_seeds\": " << n_seeds << ",\n";
    js << "  \"seed_start\": " << seed_start << ",\n";
    js << "  \"wall_seconds\": " << wall_sec << ",\n";
    js << "  \"checkpoint_t25k_seeds\": " << ckpt_seeds << ",\n";
    js << "  \"checkpoint_t25k_max_diff\": " << std::setprecision(10) << max_ckpt_diff << std::setprecision(6) << ",\n";
    js << "  \"arms\": {\n";

    for (int arm = 0; arm < so10e49::N_ARMS; ++arm) {
        std::vector<so10e49::RunResult> arm_res;
        for (int r = 0; r < n_seeds; ++r) {
            arm_res.push_back(results[arm * n_seeds + r]);
        }

        bool all_fin = true, all_bnd = true;
        std::vector<double> dead_v, seize_v, e1_v, e3_v, e5_v, bp_v;
        for (const auto& x : arm_res) {
            if (!x.all_finite) all_fin = false;
            if (!x.weight_norm_bounded) all_bnd = false;
            dead_v.push_back(x.dead_neuron_frac);
            seize_v.push_back(x.seizure_neuron_frac);
            e1_v.push_back(x.novel_era1.gain);
            e3_v.push_back(x.novel_era3.gain);
            e5_v.push_back(x.novel_era5.gain);
            bp_v.push_back(x.broadcast_precision_overall);
        }

        double dead_m, dead_s, seize_m, seize_s, e1_m, e1_s, e3_m, e3_s, e5_m, e5_s, bp_m, bp_s;
        mean_sd(dead_v, dead_m, dead_s);
        mean_sd(seize_v, seize_m, seize_s);
        mean_sd(e1_v, e1_m, e1_s);
        mean_sd(e3_v, e3_m, e3_s);
        mean_sd(e5_v, e5_m, e5_s);
        mean_sd(bp_v, bp_m, bp_s);

        std::printf("\n=== Arm %d: %s ===\n", arm, so10e49::arm_name(arm));
        std::printf("  ALL_FINITE=%s  WEIGHT_BOUNDED=%s  DEAD=%.3f  SEIZE=%.3f  BCAST_PREC=%.3f\n",
                    all_fin ? "OK" : "FAIL", all_bnd ? "OK" : "FAIL",
                    dead_m, seize_m, bp_m);
        std::printf("  NOVEL_GAIN: Era1(8k-10k)=%+.4f(%.4f)  Era3(28k-30k)=%+.4f(%.4f)  Era5(48k-50k)=%+.4f(%.4f)\n",
                    e1_m, e1_s, e3_m, e3_s, e5_m, e5_s);
        std::printf("  t     | sigma(sd)    | alpha(ks)    | Q_mod | Q_conc | C_clus | turn  | ||W||/W5k | dead  | seize | b_prec(n)\n");

        js << "    \"" << so10e49::arm_name(arm) << "\": {\n";
        js << "      \"all_finite\": " << (all_fin ? "true" : "false") << ",\n";
        js << "      \"weight_norm_bounded\": " << (all_bnd ? "true" : "false") << ",\n";
        js << "      \"dead_neuron_frac_mean\": " << dead_m << ", \"dead_neuron_frac_sd\": " << dead_s << ",\n";
        js << "      \"seizure_neuron_frac_mean\": " << seize_m << ", \"seizure_neuron_frac_sd\": " << seize_s << ",\n";
        js << "      \"broadcast_precision_overall_mean\": " << bp_m << ", \"broadcast_precision_overall_sd\": " << bp_s << ",\n";
        js << "      \"novel_era1_gain_mean\": " << e1_m << ", \"novel_era1_gain_sd\": " << e1_s << ",\n";
        js << "      \"novel_era3_gain_mean\": " << e3_m << ", \"novel_era3_gain_sd\": " << e3_s << ",\n";
        js << "      \"novel_era5_gain_mean\": " << e5_m << ", \"novel_era5_gain_sd\": " << e5_s << ",\n";
        js << "      \"trajectory\": [\n";

        for (int s_idx = 0; s_idx < so10e49::N_SAMPLES; ++s_idx) {
            auto ext = [&](auto fn) {
                std::vector<double> v;
                for (const auto& x : arm_res) v.push_back(fn(x.snapshots[s_idx]));
                return v;
            };
            double sig_m, sig_s, rt_m, rt_s, al_m, al_s, ks_m, ks_s;
            double q_m, q_s, cq_m, cq_s, c_m, c_s, tr_m, tr_s;
            double wr_m, wr_s, fr_m, fr_s, df_m, df_s, sf_m, sf_s;
            double bp_wm, bp_ws, bt_wm, bt_ws;
            mean_sd(ext([](const auto& x){ return x.sigma; }), sig_m, sig_s);
            mean_sd(ext([](const auto& x){ return x.mean_rate; }), rt_m, rt_s);
            mean_sd(ext([](const auto& x){ return x.power_law_alpha; }), al_m, al_s);
            mean_sd(ext([](const auto& x){ return x.power_law_ks; }), ks_m, ks_s);
            mean_sd(ext([](const auto& x){ return x.modularity_q; }), q_m, q_s);
            mean_sd(ext([](const auto& x){ return x.concept_modularity_q; }), cq_m, cq_s);
            mean_sd(ext([](const auto& x){ return x.clustering_c; }), c_m, c_s);
            mean_sd(ext([](const auto& x){ return x.edge_turnover; }), tr_m, tr_s);
            mean_sd(ext([](const auto& x){ return x.weight_norm_ratio; }), wr_m, wr_s);
            mean_sd(ext([](const auto& x){ return x.weight_frobenius; }), fr_m, fr_s);
            mean_sd(ext([](const auto& x){ return x.dead_neuron_frac; }), df_m, df_s);
            mean_sd(ext([](const auto& x){ return x.seize_neuron_frac; }), sf_m, sf_s);
            mean_sd(ext([](const auto& x){ return x.broadcast_precision; }), bp_wm, bp_ws);
            mean_sd(ext([](const auto& x){ return static_cast<double>(x.broadcast_total); }), bt_wm, bt_ws);

            bool snap_fin = true;
            for (const auto& x : arm_res) {
                if (!x.snapshots[s_idx].all_finite) snap_fin = false;
            }

            std::printf("  %5d | %.3f(%.3f) | %.2f(%.3f) | %.3f | %+.3f | %.3f  | %.3f | %.3f     | %.3f | %.3f | %.3f(%.1f)\n",
                        so10e49::SAMPLE_TICKS[s_idx], sig_m, sig_s, al_m, ks_m,
                        q_m, cq_m, c_m, tr_m, wr_m, df_m, sf_m, bp_wm, bt_wm);

            js << "        {\"tick\":" << so10e49::SAMPLE_TICKS[s_idx]
               << ",\"era\":" << ((so10e49::SAMPLE_TICKS[s_idx] - 1) / so10e49::ERA_LEN + 1)
               << ",\"all_finite\":" << (snap_fin ? "true" : "false")
               << ",\"sigma_mean\":" << sig_m << ",\"sigma_sd\":" << sig_s
               << ",\"rate_mean\":" << rt_m << ",\"rate_sd\":" << rt_s
               << ",\"power_law_alpha_mean\":" << al_m << ",\"power_law_alpha_sd\":" << al_s
               << ",\"power_law_ks_mean\":" << ks_m
               << ",\"modularity_q_mean\":" << q_m << ",\"modularity_q_sd\":" << q_s
               << ",\"concept_modularity_q_mean\":" << cq_m << ",\"concept_modularity_q_sd\":" << cq_s
               << ",\"clustering_c_mean\":" << c_m << ",\"clustering_c_sd\":" << c_s
               << ",\"edge_turnover_mean\":" << tr_m << ",\"edge_turnover_sd\":" << tr_s
               << ",\"weight_norm_ratio_mean\":" << wr_m << ",\"weight_norm_ratio_sd\":" << wr_s
               << ",\"weight_frobenius_mean\":" << fr_m
               << ",\"dead_neuron_frac_mean\":" << df_m
               << ",\"seize_neuron_frac_mean\":" << sf_m
               << ",\"broadcast_precision_mean\":" << bp_wm
               << ",\"broadcast_total_mean\":" << bt_wm
               << "}" << (s_idx < so10e49::N_SAMPLES - 1 ? "," : "") << "\n";
        }
        js << "      ]\n    }" << (arm + 1 < so10e49::N_ARMS ? "," : "") << "\n";
    }
    js << "  }\n}\n";

    if (!out_path.empty()) {
        auto pp = std::filesystem::path(out_path).parent_path();
        if (!pp.empty()) std::filesystem::create_directories(pp);
        std::ofstream ofs(out_path);
        ofs << js.str();
        std::printf("\nSaved JSON to %s\n", out_path.c_str());
    }
    return 0;
}
