// ============================================================================
// SynapticContinuum — SO-19 ContinuumCore v2 Integrated Developmental Stress
// Probe (CPU_REF / CUDA_GPU / METAL_GPU)
// ============================================================================
// Non-episodic 5-phase wall-clock developmental stress test:
//   Phase A (0.00..0.25): Familiar experience (MorphoWorld Stages 1-2)
//   Phase B (0.25..0.45): Prolonged TRUE sensory silence (I_ext = 0)
//   Phase C (0.45..0.70): Novel / contextual / contradictory + rare 4x salience
//   Phase D (0.70..0.85): Live Vivarium typed interventions (no reset/restart)
//   Phase E (0.85..1.00): Second silence + retention cues + SC19V3 save/restore
//                         continuation (20 steps on restored individual)
// ============================================================================

#include "so19_morpho_world.hpp"
#include "continuum/continuum_arena.hpp"
#include "continuum/continuum_math_common.hpp"
#include "continuum/continuum_v2_engine.hpp"
#include "continuum/continuum_v2_serialize.hpp"
#include "continuum/backends/backend_cpu.hpp"
#include "continuum/backends/backend_cuda.hpp"
#include "continuum/backends/backend_metal.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <sys/resource.h>
#include <unistd.h>

#if defined(SC_ENABLE_CUDA)
#include <cuda_runtime.h>
#endif

namespace {

using namespace so19;
using namespace so19::continuum::v2;

struct StressOpts {
    std::string backend = "cpu";        // cpu | cuda | metal
    uint8_t det = 0;                    // 0 = production parallel, 1 = deterministic reduction
    double wall_sec = 600.0;            // default 10 min
    uint32_t init_nodes = 8192;
    uint32_t init_trajs = 256;
    uint32_t dim_groups = 2;
    uint64_t seed = 230501ULL;
    int cuda_device = 0;
    std::string out_json;
    std::string tag = "stress_probe";
};

StressOpts parse_args(int argc, char** argv) {
    StressOpts o;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const std::string& f) -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("Missing value for " + f);
            return std::string(argv[++i]);
        };
        if (a == "--backend") o.backend = need(a);
        else if (a == "--det") o.det = static_cast<uint8_t>(std::stoi(need(a)) ? 1 : 0);
        else if (a == "--wall-sec") o.wall_sec = std::stod(need(a));
        else if (a == "--init-nodes") o.init_nodes = static_cast<uint32_t>(std::stoul(need(a)));
        else if (a == "--init-trajs") o.init_trajs = static_cast<uint32_t>(std::stoul(need(a)));
        else if (a == "--dim-groups") o.dim_groups = static_cast<uint32_t>(std::stoul(need(a)));
        else if (a == "--seed") o.seed = static_cast<uint64_t>(std::stoull(need(a)));
        else if (a == "--cuda-device") o.cuda_device = std::stoi(need(a));
        else if (a == "--out-json") o.out_json = need(a);
        else if (a == "--tag") o.tag = need(a);
        else throw std::runtime_error("Unknown argument: " + a);
    }
    if (o.backend != "cpu" && o.backend != "cuda" && o.backend != "metal") {
        throw std::runtime_error("Invalid --backend (expected cpu|cuda|metal)");
    }
    if (o.wall_sec <= 0.0) throw std::runtime_error("--wall-sec must be > 0");
    if (o.dim_groups < 1u) o.dim_groups = 1u;
    if (o.dim_groups > 4u) o.dim_groups = 4u;
    return o;
}

double get_rss_mb() {
    struct rusage ru{};
    if (getrusage(RUSAGE_SELF, &ru) != 0) return 0.0;
#if defined(__APPLE__)
    return static_cast<double>(ru.ru_maxrss) / (1024.0 * 1024.0);
#else
    return static_cast<double>(ru.ru_maxrss) / 1024.0;
#endif
}

std::string json_f(double v) {
    if (!std::isfinite(v)) return "null";
    std::ostringstream os;
    os << std::setprecision(9) << v;
    return os.str();
}

std::string json_esc(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 4);
    for (char c : s) {
        if (c == '"' || c == '\\') out.push_back('\\');
        else if (c == '\n') { out += "\\n"; continue; }
        else if (c == '\r') { out += "\\r"; continue; }
        else if (c == '\t') { out += "\\t"; continue; }
        out.push_back(c);
    }
    return out;
}

struct BackendHandle {
    std::unique_ptr<IContinuumBackend> ptr;
    std::string device_name = "CPU_REF";
    MetalContinuumBackend* metal_raw = nullptr;
    CudaContinuumBackend* cuda_raw = nullptr;
};

BackendHandle make_backend(const StressOpts& opts) {
    BackendHandle h{};
    if (opts.backend == "cpu") {
        h.ptr = std::make_unique<CpuContinuumBackend>();
        h.device_name = "CPU_REF";
        return h;
    }
    if (opts.backend == "cuda") {
#if defined(SC_ENABLE_CUDA)
        cudaError_t err = cudaSetDevice(opts.cuda_device);
        if (err != cudaSuccess) {
            throw std::runtime_error(std::string("cudaSetDevice failed: ") + cudaGetErrorString(err));
        }
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, opts.cuda_device) == cudaSuccess) {
            h.device_name = std::string(prop.name) + " (cuda:" + std::to_string(opts.cuda_device) + ")";
        } else {
            h.device_name = "CUDA_GPU:" + std::to_string(opts.cuda_device);
        }
        auto b = std::make_unique<CudaContinuumBackend>(opts.cuda_device);
        h.cuda_raw = b.get();
        h.ptr = std::move(b);
        return h;
#else
        throw std::runtime_error("Binary compiled without SC_ENABLE_CUDA");
#endif
    }
    if (opts.backend == "metal") {
#if defined(SC_ENABLE_METAL)
        auto b = std::make_unique<MetalContinuumBackend>();
        if (!b->is_available()) throw std::runtime_error("Metal device unavailable");
        h.device_name = b->device_caps().device_name;
        h.metal_raw = b.get();
        h.ptr = std::move(b);
        return h;
#else
        throw std::runtime_error("Binary compiled without SC_ENABLE_METAL");
#endif
    }
    throw std::runtime_error("Unsupported backend");
}

ResourceBudget build_budget(const StressOpts& opts) {
    ResourceBudget b{};
    const uint32_t need_node_pages = (opts.init_nodes + NODE_PAGE_CAP - 1u) / NODE_PAGE_CAP + 32u;
    const uint32_t need_traj_pages = std::max(16u, (opts.init_trajs + TRAJ_PAGE_CAP - 1u) / TRAJ_PAGE_CAP + 16u);
    const uint32_t need_act_pages  = std::max(64u, (opts.init_trajs * 2u + ACT_PAGE_CAP - 1u) / ACT_PAGE_CAP + 64u);
    const uint32_t need_edge_pages = std::max(64u, (opts.init_nodes * 2u + EDGE_PAGE_CAP - 1u) / EDGE_PAGE_CAP + 32u);
    b.max_node_pages       = std::max(32u, need_node_pages);
    b.max_act_pages        = need_act_pages;
    b.max_traj_pages       = need_traj_pages;
    b.max_edge_pages       = need_edge_pages;
    b.max_cold_pages       = 64u;
    b.max_dim_group_pages  = b.max_node_pages * opts.dim_groups + 32u;
    b.max_frontier_items   = 4096u;
    b.max_pending_preds    = 256u;
    b.max_seg_messages     = 1024u;
    b.max_morpho_proposals = 256u;
    b.max_weak_forks_per_traj = 3u;
    b.max_horizon_cap      = 12u;
    return b;
}

// Fast 16x16 Jacobi eigensolver for sampled embedding effective rank
double compute_geom_eff_rank(const ContinuumV2State& st) {
    constexpr uint32_t MAX_SAMPLES = 256u;
    std::vector<std::array<float, DIM_TILE>> samples;
    samples.reserve(MAX_SAMPLES);

    // Count active nodes first to stride evenly
    uint32_t total_active = 0;
    for (const auto& np : st.node_pages) {
        for (uint32_t s = 0; s < NODE_PAGE_CAP; ++s) {
            if (np.status[s] == static_cast<uint8_t>(NodeStatusV2::ACTIVE)) total_active++;
        }
    }
    if (total_active < 2u) return 1.0;

    const uint32_t stride = std::max(1u, total_active / MAX_SAMPLES);
    uint32_t seen = 0;
    for (const auto& np : st.node_pages) {
        for (uint32_t s = 0; s < NODE_PAGE_CAP; ++s) {
            if (np.status[s] != static_cast<uint8_t>(NodeStatusV2::ACTIVE)) continue;
            if ((seen % stride) == 0 && samples.size() < MAX_SAMPLES) {
                std::array<float, DIM_TILE> v{};
                bool ok = true;
                for (uint32_t d = 0; d < DIM_TILE; ++d) {
                    v[d] = np.embed[s][d];
                    if (!std::isfinite(v[d])) ok = false;
                }
                if (ok) samples.push_back(v);
            }
            seen++;
        }
    }
    const size_t n = samples.size();
    if (n < 2) return 1.0;

    double mean[DIM_TILE]{};
    for (const auto& v : samples) {
        for (uint32_t d = 0; d < DIM_TILE; ++d) mean[d] += static_cast<double>(v[d]);
    }
    for (uint32_t d = 0; d < DIM_TILE; ++d) mean[d] /= static_cast<double>(n);

    double cov[DIM_TILE][DIM_TILE]{};
    const double inv_n = 1.0 / static_cast<double>(n - 1);
    for (const auto& v : samples) {
        double c[DIM_TILE];
        for (uint32_t d = 0; d < DIM_TILE; ++d) c[d] = static_cast<double>(v[d]) - mean[d];
        for (uint32_t i = 0; i < DIM_TILE; ++i) {
            for (uint32_t j = i; j < DIM_TILE; ++j) {
                cov[i][j] += c[i] * c[j];
            }
        }
    }
    for (uint32_t i = 0; i < DIM_TILE; ++i) {
        for (uint32_t j = i; j < DIM_TILE; ++j) {
            cov[i][j] *= inv_n;
            cov[j][i] = cov[i][j];
        }
    }

    // Cyclic Jacobi rotations on 16x16 symmetric matrix
    for (int sweep = 0; sweep < 12; ++sweep) {
        double off = 0.0;
        for (uint32_t p = 0; p < DIM_TILE; ++p) {
            for (uint32_t q = p + 1; q < DIM_TILE; ++q) {
                double apq = cov[p][q];
                off += std::fabs(apq);
                if (std::fabs(apq) < 1e-12) continue;
                double diff = cov[q][q] - cov[p][p];
                double tau = diff / (2.0 * apq);
                double t = (tau >= 0.0)
                               ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                               : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
                double cs = 1.0 / std::sqrt(1.0 + t * t);
                double sn = t * cs;

                double app = cov[p][p];
                double aqq = cov[q][q];
                cov[p][p] = app - t * apq;
                cov[q][q] = aqq + t * apq;
                cov[p][q] = 0.0;
                cov[q][p] = 0.0;
                for (uint32_t k = 0; k < DIM_TILE; ++k) {
                    if (k == p || k == q) continue;
                    double akp = cov[k][p];
                    double akq = cov[k][q];
                    cov[k][p] = cs * akp - sn * akq;
                    cov[p][k] = cov[k][p];
                    cov[k][q] = sn * akp + cs * akq;
                    cov[q][k] = cov[k][q];
                }
            }
        }
        if (off < 1e-10) break;
    }

    double sum_ev = 0.0;
    double ev[DIM_TILE]{};
    for (uint32_t i = 0; i < DIM_TILE; ++i) {
        ev[i] = std::max(0.0, cov[i][i]);
        sum_ev += ev[i];
    }
    if (sum_ev <= 1e-12) return 1.0;

    double ent = 0.0;
    for (uint32_t i = 0; i < DIM_TILE; ++i) {
        if (ev[i] > 1e-15) {
            double p = ev[i] / sum_ev;
            ent -= p * std::log(p);
        }
    }
    return std::exp(ent);
}

// Gini coefficient over active node hit_counts (detects retrieval monopolies)
double compute_retrieval_gini(const ContinuumV2State& st) {
    std::vector<double> hits;
    hits.reserve(st.node_pages.size() * NODE_PAGE_CAP);
    double sum = 0.0;
    for (const auto& np : st.node_pages) {
        for (uint32_t s = 0; s < NODE_PAGE_CAP; ++s) {
            if (np.status[s] != static_cast<uint8_t>(NodeStatusV2::ACTIVE)) continue;
            double h = static_cast<double>(np.hit_count[s]);
            hits.push_back(h);
            sum += h;
        }
    }
    const size_t n = hits.size();
    if (n == 0 || sum <= 0.0) return 0.0;
    std::sort(hits.begin(), hits.end());
    double weighted = 0.0;
    for (size_t i = 0; i < n; ++i) {
        weighted += static_cast<double>(i + 1) * hits[i];
    }
    double g = (2.0 * weighted) / (static_cast<double>(n) * sum) - static_cast<double>(n + 1) / static_cast<double>(n);
    return std::clamp(g, 0.0, 1.0);
}

struct StateScan {
    uint32_t nodes = 0;
    uint32_t active_nodes = 0;
    uint32_t edges = 0;
    uint64_t live_acts = 0;
    uint64_t total_acts = 0;
    uint32_t trajs = 0;
    uint32_t active_trajs = 0;
    uint64_t total_traj_len = 0;
    double mean_traj_energy = 0.0;
    double mean_traj_priority = 0.0;
    bool finite_ok = true;
};

StateScan scan_state(const ContinuumV2State& s) {
    StateScan c{};
    for (const auto& np : s.node_pages) {
        for (uint32_t i = 0; i < NODE_PAGE_CAP; ++i) {
            uint8_t st = np.status[i];
            if (st == static_cast<uint8_t>(NodeStatusV2::UNUSED)) continue;
            c.nodes++;
            if (st == static_cast<uint8_t>(NodeStatusV2::ACTIVE)) c.active_nodes++;
            for (uint32_t o = 0; o < D_OUT_V2; ++o)
                if (!std::isfinite(np.y_proto[i][o])) c.finite_ok = false;
            for (uint32_t d = 0; d < DIM_TILE; ++d)
                if (!std::isfinite(np.embed[i][d])) c.finite_ok = false;
        }
    }
    for (const auto& ep : s.edge_pages) {
        for (uint32_t i = 0; i < EDGE_PAGE_CAP; ++i)
            if (ep.active[i]) c.edges++;
    }
    for (const auto& ap : s.act_pages) {
        for (uint32_t i = 0; i < ACT_PAGE_CAP; ++i) {
            if (ap.logical_id[i] == 0) continue;
            c.live_acts++;
            for (uint32_t m = 0; m < D_MOD_V2; ++m)
                if (!std::isfinite(ap.m_snap[i][m])) c.finite_ok = false;
            if (!std::isfinite(ap.energy[i])) c.finite_ok = false;
        }
    }
    c.total_acts = c.live_acts + s.stats.hot_acts_reclaimed;

    double e_sum = 0.0, p_sum = 0.0;
    uint32_t ep_cnt = 0;
    for (const auto& tp : s.traj_pages) {
        for (uint32_t i = 0; i < TRAJ_PAGE_CAP; ++i) {
            if (tp.logical_id[i] == 0) continue;
            c.trajs++;
            c.total_traj_len += tp.length[i];
            if (!std::isfinite(tp.energy[i]) || !std::isfinite(tp.priority[i])) c.finite_ok = false;
            if (tp.status[i] == static_cast<uint8_t>(TrajectoryStatusV2::ACTIVE) ||
                tp.status[i] == static_cast<uint8_t>(TrajectoryStatusV2::WEAK_SPECULATIVE)) {
                c.active_trajs++;
                e_sum += static_cast<double>(tp.energy[i]);
                p_sum += static_cast<double>(tp.priority[i]);
                ep_cnt++;
            }
        }
    }
    if (ep_cnt > 0) {
        c.mean_traj_energy = e_sum / static_cast<double>(ep_cnt);
        c.mean_traj_priority = p_sum / static_cast<double>(ep_cnt);
    }
    for (uint32_t r = 0; r < std::min<uint32_t>(s.active_region_count, MAX_REGIONS_V2); ++r) {
        for (uint32_t m = 0; m < D_MOD_V2; ++m)
            if (!std::isfinite(s.regions[r].mod_local[m])) c.finite_ok = false;
        for (uint32_t l = 0; l < NUM_LAWS_V2; ++l)
            if (!std::isfinite(s.regions[r].law_mix[l])) c.finite_ok = false;
    }
    return c;
}

void read_transfer_bytes(const ContinuumV2Engine& engine, const BackendHandle& bh,
                         uint64_t& out_h2d, uint64_t& out_d2h) {
    out_h2d = engine.state().stats.host_to_device_bytes;
    out_d2h = engine.state().stats.device_to_host_bytes;
    if (bh.metal_raw != nullptr) {
        const AccountingStats& ds = bh.metal_raw->device_stats_snapshot();
        out_h2d = std::max(out_h2d, ds.host_to_device_bytes);
        out_d2h = std::max(out_d2h, ds.device_to_host_bytes);
    } else if (bh.cuda_raw != nullptr) {
        AccountingStats cs{};
        if (bh.cuda_raw->readback_stats(cs) == CudaBackendStatus::OK) {
            out_h2d = std::max(out_h2d, cs.host_to_device_bytes);
            out_d2h = std::max(out_d2h, cs.device_to_host_bytes);
        }
    }
}

// ============================================================================
// Objective 1: Substantial REAL Runnable Initial State
// ============================================================================
struct SeededSummary {
    uint32_t nodes = 0;
    uint32_t active_nodes = 0;
    uint32_t edges = 0;
    uint64_t acts = 0;
    uint32_t trajs = 0;
    uint32_t frontier_size = 0;
    uint32_t dim_groups = 1;
    uint64_t sentinel_act_id = 0;
    std::array<float, D_MOD_V2> sentinel_msnap{};
};

SeededSummary seed_runnable_population(ContinuumV2State& st, const StressOpts& opts) {
    SeededSummary sum{};
    sum.dim_groups = opts.dim_groups;
    st.active_segment_count = 8u;
    const uint32_t n_seg = std::max(1u, std::min<uint32_t>(st.active_segment_count, MAX_SEGMENTS_V2));
    const uint32_t n_reg = std::max(1u, std::min<uint32_t>(st.active_region_count, MAX_REGIONS_V2));

    std::vector<uint64_t> node_ids;
    node_ids.reserve(opts.init_nodes);
    for (const auto& np : st.node_pages) {
        for (uint32_t s = 0; s < NODE_PAGE_CAP; ++s) {
            if (np.status[s] != static_cast<uint8_t>(NodeStatusV2::UNUSED)) {
                node_ids.push_back(np.logical_id[s]);
            }
        }
    }

    // 1. Seed active nodes deterministically across 8 segments
    uint32_t seg_rr = 0;
    while (node_ids.size() < opts.init_nodes) {
        const uint32_t seg = seg_rr % n_seg;
        seg_rr++;
        uint32_t pidx = INVALID_U32, sidx = INVALID_U32;
        if (!detail::alloc_node_slot(st, seg, pidx, sidx)) break;
        NodePage& np = st.node_pages[pidx];
        const uint64_t nid = st.allocate_host_logical_id();
        np.logical_id[sidx] = nid;
        np.generation[sidx] = 1;
        np.segment_id[sidx] = seg;
        np.geom_version[sidx] = st.geom_version;
        np.status[sidx] = static_cast<uint8_t>(NodeStatusV2::ACTIVE);
        np.local_dim[sidx] = 2;
        np.dim_group_count[sidx] = static_cast<uint8_t>(opts.dim_groups);
        np.active_count++;

        for (uint32_t d = 0; d < D_OBS_V2; ++d) np.w_x[sidx][d] = st.rng.uniform(-0.25f, 0.25f);
        detail::normalize_arr<D_OBS_V2>(np.w_x[sidx]);
        for (uint32_t d = 0; d < D_CTX_V2; ++d) np.w_c[sidx][d] = st.rng.uniform(-0.25f, 0.25f);
        detail::normalize_arr<D_CTX_V2>(np.w_c[sidx]);
        for (uint32_t d = 0; d < DIM_TILE; ++d) np.embed[sidx][d] = st.rng.uniform(-0.40f, 0.40f);
        detail::normalize_arr<DIM_TILE>(np.embed[sidx]);
        for (uint32_t o = 0; o < D_OUT_V2; ++o) {
            np.y_proto[sidx][o] = st.rng.uniform(-0.30f, 0.30f);
            np.y_alt[sidx][o] = np.y_proto[sidx][o];
        }
        detail::normalize_arr<D_OUT_V2>(np.y_proto[sidx]);
        detail::normalize_arr<D_OUT_V2>(np.y_alt[sidx]);
        for (uint32_t k = 0; k < D_LOCAL_TILE; ++k) {
            for (uint32_t d = 0; d < D_OBS_V2; ++d) {
                np.subspace[sidx][k][d] = (d == k) ? 1.0f : 0.0f;
            }
        }
        np.region_weights[sidx][seg % n_reg] = 1.0f;
        np.maturity[sidx] = 0.30f;
        np.spread_ema[sidx] = 0.25f;
        np.err_ema[sidx] = 0.20f;
        np.residual_consistency[sidx] = 1.0f;
        np.hit_count[sidx] = 1;

        if (DimGroupPage* dg = detail::find_dim_group_mut(st, pidx, 0)) {
            std::memcpy(dg->coords[sidx], np.embed[sidx], sizeof(float) * DIM_TILE);
            for (uint32_t d = 0; d < DIM_TILE; ++d) dg->diag_precision[sidx][d] = 1.0f;
        }
        st.node_id_map.insert(Handle64{nid, pidx, sidx, 1u, 0u});
        node_ids.push_back(nid);
    }
    for (uint32_t seg = 0; seg < n_seg; ++seg) {
        detail::refresh_segment_centroid(st, seg);
    }

    // 2. Attach extra DimGroupPages when dim_groups > 1
    for (uint32_t g = 1; g < opts.dim_groups; ++g) {
        for (uint32_t pidx = 0; pidx < static_cast<uint32_t>(st.node_pages.size()); ++pidx) {
            if (st.dim_group_pages.size() >= st.budget.max_dim_group_pages) break;
            if (detail::find_dim_group_mut(st, pidx, g) != nullptr) continue;
            DimGroupPage dg{};
            dg.group_id = g;
            dg.node_page_idx = pidx;
            dg.geom_version = st.geom_version;
            dg.active_dims = DIM_TILE;
            for (uint32_t s = 0; s < NODE_PAGE_CAP; ++s) {
                for (uint32_t d = 0; d < DIM_TILE; ++d) {
                    dg.coords[s][d] = st.rng.uniform(-0.3f, 0.3f);
                    dg.diag_precision[s][d] = 1.0f;
                }
                if (st.node_pages[pidx].status[s] != static_cast<uint8_t>(NodeStatusV2::UNUSED)) {
                    st.node_pages[pidx].dim_group_count[s] = static_cast<uint8_t>(opts.dim_groups);
                }
            }
            st.dim_group_pages.push_back(dg);
        }
    }

    // 3. Seed directed edges (~2 per node)
    const uint32_t target_edges = std::min<uint32_t>(
        static_cast<uint32_t>(node_ids.size()) * 2u,
        st.budget.max_edge_pages * EDGE_PAGE_CAP / 2u);
    for (uint32_t e = 0; e < target_edges && node_ids.size() > 1; ++e) {
        const uint64_t src_id = node_ids[e % node_ids.size()];
        const uint64_t dst_id = node_ids[(e * 7u + 3u) % node_ids.size()];
        if (src_id == dst_id) continue;
        Handle64 sh{}, dh{};
        if (!st.resolve_node_handle(src_id, sh) || !st.resolve_node_handle(dst_id, dh)) continue;
        const uint32_t src_seg = st.node_pages[sh.page_idx].segment_id[sh.slot_idx];
        const uint32_t dst_seg = st.node_pages[dh.page_idx].segment_id[dh.slot_idx];
        uint32_t epidx = INVALID_U32, esidx = INVALID_U32;
        if (!detail::alloc_edge_slot(st, src_seg, epidx, esidx)) break;
        EdgePage& ep = st.edge_pages[epidx];
        const uint64_t eid = st.allocate_host_logical_id();
        ep.logical_id[esidx] = eid;
        ep.generation[esidx] = 1;
        ep.src_node_id[esidx] = src_id;
        ep.dst_node_id[esidx] = dst_id;
        ep.src_segment_id[esidx] = src_seg;
        ep.dst_segment_id[esidx] = dst_seg;
        ep.kind[esidx] = static_cast<uint8_t>(EdgeKindV2::DIRECTED_TRANSITION);
        ep.active[esidx] = 1;
        ep.weight[esidx] = st.rng.uniform(0.25f, 0.75f);
        ep.usage_ema[esidx] = 0.5f;
        ep.active_count++;
        st.edge_id_map.insert(Handle64{eid, epidx, esidx, 1u, 0u});
    }

    // 4. Seed living trajectories with historical Activations, node hist_refs, and initial runnable frontier
    const uint32_t initial_frontier_cap = std::min<uint32_t>(opts.init_trajs, 128u);
    for (uint32_t t = 0; t < opts.init_trajs && !node_ids.empty(); ++t) {
        uint32_t tpidx = INVALID_U32, tsidx = INVALID_U32;
        uint32_t apidx = INVALID_U32, asidx = INVALID_U32;
        if (!detail::alloc_traj_slot(st, tpidx, tsidx)) break;
        if (!detail::alloc_act_slot(st, 0, apidx, asidx)) break;

        const uint64_t nid = node_ids[(t * 13u) % node_ids.size()];
        Handle64 nh{};
        if (!st.resolve_node_handle(nid, nh)) continue;
        NodePage& np = st.node_pages[nh.page_idx];
        const uint32_t ns = nh.slot_idx;

        const uint64_t tid = st.allocate_host_logical_id();
        const uint64_t aid = st.allocate_host_logical_id();
        const uint32_t seg = np.segment_id[ns];
        const uint32_t reg = seg % n_reg;

        ActivationPage& ap = st.act_pages[apidx];
        ap.logical_id[asidx] = aid;
        ap.generation[asidx] = 1;
        ap.stage_completed_mask[asidx] = STAGE_INGESTED | STAGE_GEOM_DONE | STAGE_HIST_DONE | STAGE_GROUNDED;
        ap.traj_logical_id[asidx] = tid;
        ap.orig_node_logical_id[asidx] = nid;
        ap.orig_geom_version[asidx] = st.geom_version;
        ap.segment_id[asidx] = seg;
        ap.law_version[asidx] = st.law_version;
        ap.causal_depth[asidx] = 1;
        ap.provenance[asidx] = static_cast<uint8_t>(ProvenanceV2::OBSERVED);
        ap.flags[asidx] = (1u << 0) | (1u << 2); // has_in | has_out
        ap.native_time[asidx] = 0.0;
        ap.energy[asidx] = 0.8f;
        ap.prob_env[asidx] = 0.7f;
        ap.priority[asidx] = 0.55f;
        ap.credit_weight[asidx] = 1.0f;
        std::memcpy(ap.z_geom[asidx], np.embed[ns], sizeof(float) * DIM_TILE);
        std::memcpy(ap.y_outcome[asidx], np.y_proto[ns], sizeof(float) * D_OUT_V2);
        for (uint32_t m = 0; m < D_MOD_V2; ++m) {
            ap.m_snap[asidx][m] = 0.125f * static_cast<float>((t + m) % 5u + 1u);
        }
        ap.used_count++;

        uint32_t aflags = HFLAG_OBSERVED_IMMUT;
        if (sum.sentinel_act_id == 0) {
            sum.sentinel_act_id = aid;
            for (uint32_t m = 0; m < D_MOD_V2; ++m) sum.sentinel_msnap[m] = ap.m_snap[asidx][m];
            aflags |= HFLAG_PINNED_EXCEPTION;
            ap.flags[asidx] |= (1u << 6); // pinned_exc
        }
        st.act_id_map.insert(Handle64{aid, apidx, asidx, 1u, aflags});

        // Register real hist_ref on node
        const uint32_t rh = np.ref_head[ns] % NODE_REF_RING;
        np.hist_refs[ns][rh] = NodeRefSlot{aid, tid, apidx, asidx, 1u, 0.0f};
        np.ref_head[ns] = (rh + 1u) % NODE_REF_RING;
        if (np.ref_count[ns] < NODE_REF_RING) np.ref_count[ns]++;

        TrajectoryPage& tp = st.traj_pages[tpidx];
        tp.logical_id[tsidx] = tid;
        tp.generation[tsidx] = 1;
        tp.head_act_id[tsidx] = aid;
        tp.root_act_id[tsidx] = aid;
        tp.primary_region_id[tsidx] = reg;
        tp.primary_segment_id[tsidx] = seg;
        tp.status[tsidx] = static_cast<uint8_t>(TrajectoryStatusV2::ACTIVE);
        tp.length[tsidx] = 1;
        tp.horizon_depth[tsidx] = 1;
        tp.max_horizon_budget[tsidx] = 4;
        tp.prob_env[tsidx] = 0.7f;
        tp.energy[tsidx] = 0.8f;
        tp.priority[tsidx] = 0.6f;
        tp.cadence_scale[tsidx] = 1.0f;
        tp.temporal_tau[tsidx] = 20.0f;
        tp.depth_lambda[tsidx] = 4.0f;
        std::memcpy(tp.z_head[tsidx], ap.z_geom[asidx], sizeof(float) * DIM_TILE);
        tp.active_count++;
        st.traj_id_map.insert(Handle64{tid, tpidx, tsidx, 1u, 0u});

        // Enqueue initial runnable WorkItem in frontier
        if (t < initial_frontier_cap && st.frontier.size() < st.budget.max_frontier_items) {
            WorkItem wi{};
            wi.op_type = OP_FRONTIER_PROPAGATE;
            wi.dim_group_id = 0;
            wi.segment_id = seg;
            wi.region_id = reg;
            wi.act_logical_id = aid;
            wi.traj_logical_id = tid;
            wi.node_logical_id = nid;
            wi.ready_time = 0.0;
            wi.expire_time = 25.0;
            wi.priority = 0.6f;
            wi.prob_env = 0.7f;
            st.frontier.push_back(wi);
        }
    }

    const StateScan sc = scan_state(st);
    sum.nodes = sc.nodes;
    sum.active_nodes = sc.active_nodes;
    sum.edges = sc.edges;
    sum.acts = sc.total_acts;
    sum.trajs = sc.trajs;
    sum.frontier_size = static_cast<uint32_t>(st.frontier.size());
    return sum;
}

// ============================================================================
// Phase & Telemetry Structures
// ============================================================================
enum PhaseIdx : int { PHASE_A = 0, PHASE_B = 1, PHASE_C = 2, PHASE_D = 3, PHASE_E = 4 };

const char* phase_name(int p) {
    switch (p) {
        case PHASE_A: return "A_familiar";
        case PHASE_B: return "B_silence1";
        case PHASE_C: return "C_novel_contradict";
        case PHASE_D: return "D_vivarium_live";
        case PHASE_E: return "E_silence2_retention";
        default: return "unknown";
    }
}

struct PhaseMetrics {
    double wall_sec = 0.0;
    uint64_t steps = 0;
    uint64_t ops_start = 0;
    uint64_t ops_end = 0;
    uint64_t acts_start = 0;
    uint64_t acts_end = 0;
    uint64_t traj_len_start = 0;
    uint64_t traj_len_end = 0;
    uint64_t weak_start = 0;
    uint64_t weak_end = 0;
    uint64_t quiet_steps = 0;
    bool entered = false;
    bool exited = false;
};

struct TimelineSnapshot {
    double elapsed_sec = 0.0;
    std::string phase;
    uint64_t ticks = 0;
    double native_time = 0.0;
    uint64_t ops_total = 0;
    uint32_t nodes = 0;
    uint32_t active_nodes = 0;
    uint32_t edges = 0;
    uint64_t acts = 0;
    uint32_t trajs = 0;
    uint64_t weak_forks = 0;
    uint64_t morpho_commits = 0;
    uint64_t quiet_steps = 0;
    uint32_t frontier_size = 0;
    uint64_t h2d_bytes = 0;
    uint64_t d2h_bytes = 0;
    double rss_mb = 0.0;
    double geom_eff_rank = 1.0;
    double retrieval_gini = 0.0;
    double mean_traj_energy = 0.0;
    double mean_traj_priority = 0.0;
    double pred_mse_ema = 0.0;
    bool finite_ok = true;
};

struct InterventionRecord {
    std::string type;
    std::string detail;
    bool applied = false;
    uint32_t law_version_before = 0;
    uint32_t law_version_after = 0;
    bool unrelated_state_preserved = false;
    bool verified = false;
    bool no_reset_confirmed = false;
};

struct CheckpointReport {
    std::string path;
    size_t bin_bytes = 0;
    bool sc19v3_save_ok = false;
    bool sc19v3_restore_ok = false;
    bool id_maps_ok = false;
    bool state_preserved_ok = false;
    uint32_t continuation_steps = 20;
    uint64_t continuation_ops = 0;
    bool continuation_finite_ok = false;
    std::string error;
};

struct RunningMse {
    double sum = 0.0;
    uint64_t count = 0;
    void add(double v) {
        if (std::isfinite(v)) {
            sum += v;
            count++;
        }
    }
    double mean() const { return (count > 0) ? (sum / static_cast<double>(count)) : -1.0; }
};

int run_stress_probe(const StressOpts& opts) {
    const ResourceBudget budget = build_budget(opts);
    BackendHandle bh = make_backend(opts);

    ContinuumV2Engine engine;
    engine.init(opts.seed, budget, nullptr);
    engine.mutable_state().cfg.deterministic_reduction = opts.det;

    const SeededSummary seeded = seed_runnable_population(engine.mutable_state(), opts);
    const double eff_rank_start = compute_geom_eff_rank(engine.state());
    const double gini_start = compute_retrieval_gini(engine.state());
    const StateScan init_scan = scan_state(engine.state());

    uint64_t host_sync_count = 0;
    engine.set_backend(bh.ptr.get());
    bh.ptr->sync_host_to_device();
    if (bh.ptr->kind() != BackendKind::CPU_REF) {
        host_sync_count++;
    }

    if (bh.metal_raw != nullptr && !bh.metal_raw->device_caps().device_name.empty()) {
        bh.device_name = bh.metal_raw->device_caps().device_name;
    }

    MorphoWorld world(opts.seed);
    so19::Rng sched_rng(opts.seed + 7777ULL);

    // Delayed grounding queue (1-slot)
    bool has_delayed = false;
    uint64_t delayed_corr_id = 0;
    std::array<float, D_OUT_V2> delayed_y{};
    float delayed_mag = 0.0f;
    uint64_t delayed_countdown = 0;

    // 3-step trajectory episode buffer for Phase C
    std::array<WorldStep, 3> traj_ep{};
    int traj_ep_idx = 3; // 3 = empty

    // Metrics
    std::array<PhaseMetrics, 5> pmetrics{};
    std::vector<TimelineSnapshot> timeline;
    std::vector<InterventionRecord> interventions;

    RunningMse familiar_mse{};
    RunningMse novel_mse{};
    RunningMse retention_mse{};
    double pred_mse_ema = 0.0;
    uint64_t mse_ema_samples = 0;
    uint64_t pred_attempts = 0;
    uint64_t pred_ready_cnt = 0;
    uint64_t ground_attempts = 0;
    uint64_t ground_ok_cnt = 0;
    uint64_t total_steps = 0;
    uint64_t total_quiet_steps = 0;
    uint64_t silence2_ops = 0;
    double silence2_wall_sec = 0.0;
    double peak_rss_mb = get_rss_mb();

    // Intervention flags (Phase D)
    bool iv_law_done = false;
    bool iv_cadence_done = false;
    bool iv_freeze_done = false;
    bool iv_mod_done = false;
    bool iv_unfreeze_done = false;

    const double snap_interval = std::clamp(opts.wall_sec / 20.0, 0.5, 20.0);
    double next_snap_sec = snap_interval;

    auto sync_d2h_counted = [&]() {
        if (bh.ptr->kind() != BackendKind::CPU_REF) {
            engine.sync_for_host_boundary();
            host_sync_count++;
        }
    };

    auto cs_nodes = [](const CompactSummaryV2& cs) -> uint32_t {
        return cs.active_nodes + cs.tentative_nodes + cs.dormant_nodes + cs.protected_exception_nodes;
    };
    auto cs_acts = [](const CompactSummaryV2& cs) -> uint64_t {
        return static_cast<uint64_t>(cs.grounded_activations) +
               static_cast<uint64_t>(cs.imagined_activations) +
               cs.hot_acts_reclaimed;
    };
    auto cs_trajs = [](const CompactSummaryV2& cs) -> uint32_t {
        return cs.active_trajectories + cs.weak_speculative_trajectories + cs.dormant_trajectories;
    };
    auto cs_top_traj_len = [](const CompactSummaryV2& cs) -> uint64_t {
        const uint32_t n = std::min<uint32_t>(cs.top_traj_count, COMPACT_TRAJ_DIGEST_CAP);
        uint64_t s = 0;
        for (uint32_t i = 0; i < n; ++i) s += cs.top_trajs[i].length;
        return s;
    };
    auto cs_mean_energy = [](const CompactSummaryV2& cs) -> double {
        if (std::isfinite(cs.mean_traj_energy) && cs.mean_traj_energy > 0.0f) {
            return static_cast<double>(cs.mean_traj_energy);
        }
        const uint32_t n = std::min<uint32_t>(cs.top_traj_count, COMPACT_TRAJ_DIGEST_CAP);
        if (n == 0) return static_cast<double>(cs.mean_traj_energy);
        double sum = 0.0;
        for (uint32_t i = 0; i < n; ++i) sum += static_cast<double>(cs.top_trajs[i].energy);
        return sum / static_cast<double>(n);
    };
    auto cs_mean_priority = [](const CompactSummaryV2& cs) -> double {
        const uint32_t n = std::min<uint32_t>(cs.top_traj_count, COMPACT_TRAJ_DIGEST_CAP);
        if (n == 0) return 0.0;
        double sum = 0.0;
        for (uint32_t i = 0; i < n; ++i) sum += static_cast<double>(cs.top_trajs[i].priority);
        return sum / static_cast<double>(n);
    };
    auto cs_finite_ok = [](const CompactSummaryV2& cs) -> bool {
        if (!std::isfinite(cs.native_time) || !std::isfinite(cs.mean_traj_energy) ||
            !std::isfinite(cs.mean_traj_prob_env) || !std::isfinite(cs.mean_traj_uncertainty)) {
            return false;
        }
        const uint32_t rcnt = std::min<uint32_t>(cs.active_region_count, MAX_REGIONS_V2);
        for (uint32_t r = 0; r < rcnt; ++r) {
            if (!std::isfinite(cs.regions[r].cadence_rate) || !std::isfinite(cs.regions[r].err_ema)) return false;
            for (uint32_t l = 0; l < NUM_LAWS_V2; ++l) {
                if (!std::isfinite(cs.regions[r].law_mix[l])) return false;
            }
            for (uint32_t m = 0; m < D_MOD_V2; ++m) {
                if (!std::isfinite(cs.regions[r].mod_local[m])) return false;
            }
        }
        const uint32_t n = std::min<uint32_t>(cs.top_traj_count, COMPACT_TRAJ_DIGEST_CAP);
        for (uint32_t i = 0; i < n; ++i) {
            if (!std::isfinite(cs.top_trajs[i].energy) || !std::isfinite(cs.top_trajs[i].priority)) return false;
        }
        return true;
    };

    auto capture_snapshot = [&](double elapsed_sec, int phase_idx) {
        CompactSummaryV2 cs{};
        engine.query_compact_summary(cs);
        uint64_t h2d = 0, d2h = 0;
        read_transfer_bytes(engine, bh, h2d, d2h);
        const double rss = get_rss_mb();
        peak_rss_mb = std::max(peak_rss_mb, rss);

        TimelineSnapshot snap{};
        snap.elapsed_sec = elapsed_sec;
        snap.phase = phase_name(phase_idx);
        snap.ticks = total_steps;
        snap.native_time = cs.native_time;
        snap.ops_total = cs.total_ops_executed;
        snap.nodes = cs_nodes(cs);
        snap.active_nodes = cs.active_nodes;
        snap.edges = cs.active_edges;
        snap.acts = cs_acts(cs);
        snap.trajs = cs_trajs(cs);
        snap.weak_forks = cs.weak_forks_spawned;
        snap.morpho_commits = cs.morpho_proposals_committed;
        snap.quiet_steps = total_quiet_steps;
        snap.frontier_size = cs.frontier_size;
        snap.h2d_bytes = h2d;
        snap.d2h_bytes = d2h;
        snap.rss_mb = rss;
        snap.geom_eff_rank = std::numeric_limits<double>::quiet_NaN();
        snap.retrieval_gini = std::numeric_limits<double>::quiet_NaN();
        snap.mean_traj_energy = cs_mean_energy(cs);
        snap.mean_traj_priority = cs_mean_priority(cs);
        snap.pred_mse_ema = pred_mse_ema;
        snap.finite_ok = cs_finite_ok(cs);
        timeline.push_back(snap);
    };

    auto execute_sensory_step = [&](const WorldStep& ws, bool allow_delay, RunningMse* phase_mse_acc) {
        if (has_delayed) {
            if (delayed_countdown == 0) {
                ground_attempts++;
                if (engine.ground_sensory_outcome(delayed_corr_id, delayed_y, delayed_mag, false)) {
                    ground_ok_cnt++;
                }
                has_delayed = false;
            } else {
                delayed_countdown--;
            }
        }

        if (!ws.input.has_input) {
            total_quiet_steps++;
            engine.advance_native_work(8u);
            return;
        }

        const double ev_time = engine.state().native_time + 1.0;
        const uint64_t corr_id = engine.mutable_state().allocate_host_logical_id();
        const bool has_ctx = (detail::norm2_arr<D_CTX_V2>(ws.input.c_obs.data()) > 1e-6f);
        AgentPrediction pred{};
        bool pred_ready = false;
        pred_attempts++;
        engine.predict_for_sensory_event(ws.input.x_obs, ws.input.c_obs, has_ctx,
                                         corr_id, pred, ev_time, 0ULL, &pred_ready);
        if (!pred_ready) {
            pred_ready = engine.resume_pending_prediction(corr_id, pred, 4u);
        }
        if (pred_ready) {
            pred_ready_cnt++;
            if (ws.truth.kind != TrialKind::NOISE_DISTRACTOR && ws.truth.kind != TrialKind::QUIET) {
                double m = static_cast<double>(so19::mse<D_OUT>(pred.y_pred_1, ws.truth.y_true_1));
                if (ws.truth.is_bimodal) {
                    double m2 = static_cast<double>(so19::mse<D_OUT>(pred.y_pred_1, ws.truth.y_true_2));
                    m = std::min(m, m2);
                }
                if (phase_mse_acc != nullptr) phase_mse_acc->add(m);
                pred_mse_ema = (mse_ema_samples == 0) ? m : (0.95 * pred_mse_ema + 0.05 * m);
                mse_ema_samples++;
            }
        }

        if (ws.input.has_consequence) {
            if (allow_delay && !has_delayed && sched_rng.uniform01() < 0.15) {
                has_delayed = true;
                delayed_corr_id = corr_id;
                delayed_y = ws.input.y_obs;
                delayed_mag = ws.input.consequence_mag;
                delayed_countdown = 1;
                engine.advance_native_work(4u);
            } else {
                ground_attempts++;
                if (engine.ground_sensory_outcome(corr_id, ws.input.y_obs, ws.input.consequence_mag, true)) {
                    ground_ok_cnt++;
                }
                engine.advance_native_work(6u);
            }
        } else {
            engine.advance_native_work(6u);
        }
    };

    uint64_t ctrl_delta_seq = 1ULL;

    auto apply_iv_law = [&]() {
        if (iv_law_done) return;
        CompactSummaryV2 cs_before{};
        engine.query_compact_summary(cs_before);
        const uint32_t nodes_before = cs_nodes(cs_before);
        const uint32_t trajs_before = cs_trajs(cs_before);
        const double nt_before = cs_before.native_time;
        const uint32_t lv_before = cs_before.law_version;
        const float r0_mix0_before = cs_before.regions[0].law_mix[0];
        const uint32_t r0_mask_before = cs_before.regions[0].enabled_law_mask;
        const uint8_t r0_fix_before = engine.state().regions[0].investigator_fixed;
        const uint8_t r2_fix_before = engine.state().regions[2].investigator_fixed;
        const uint8_t r3_fix_before = engine.state().regions[3].investigator_fixed;

        // Shift region 1 law_mix & enabled_law_mask, mark investigator_fixed=1 via 448 B ControlDeltaPacket
        const std::array<float, NUM_LAWS_V2> new_mix{0.10f, 0.0f, 0.35f, 0.10f, 0.10f, 0.35f};
        ControlDeltaPacket delta{};
        delta.sequence_id = ctrl_delta_seq++;
        delta.apply_mask = CTRL_REGION_PATCHES;
        delta.region_patch_count = 1u;
        RegionControlPatch& rp = delta.region_patches[0];
        rp.region_id = 1u;
        rp.field_mask = RPATCH_ENABLED_LAW_MASK | RPATCH_INVESTIGATOR_FIXED | RPATCH_LAW_MIX;
        rp.enabled_law_mask = 0x3Du; // disable LAW_PHASE_BIND bit (1<<1)
        rp.investigator_fixed = 1u;
        std::memcpy(rp.law_mix, new_mix.data(), sizeof(float) * NUM_LAWS_V2);
        engine.apply_control_delta(delta);

        CompactSummaryV2 cs_after{};
        engine.query_compact_summary(cs_after);
        bool law_mix_ok = true;
        for (uint32_t l = 0; l < NUM_LAWS_V2; ++l) {
            if (std::fabs(cs_after.regions[1].law_mix[l] - new_mix[l]) > 1e-5f) {
                law_mix_ok = false;
            }
        }

        InterventionRecord rec{};
        rec.type = "set_law";
        rec.detail = "region=1 law_mix->pred_code+geom_flow enabled_mask=0x3D investigator_fixed=1";
        rec.applied = true;
        rec.law_version_before = lv_before;
        rec.law_version_after = cs_after.law_version;
        rec.unrelated_state_preserved = (engine.state().regions[0].investigator_fixed == r0_fix_before) &&
                                        (engine.state().regions[2].investigator_fixed == r2_fix_before) &&
                                        (engine.state().regions[3].investigator_fixed == r3_fix_before) &&
                                        (cs_after.regions[0].enabled_law_mask == r0_mask_before) &&
                                        (std::fabs(cs_after.regions[0].law_mix[0] - r0_mix0_before) < 1e-6f);
        rec.no_reset_confirmed = (cs_after.native_time >= nt_before) &&
                                 (cs_nodes(cs_after) == nodes_before) &&
                                 (cs_trajs(cs_after) == trajs_before);
        rec.verified = law_mix_ok && (engine.state().regions[1].investigator_fixed == 1u) &&
                       (cs_after.regions[1].enabled_law_mask == 0x3Du) &&
                       (rec.law_version_after > rec.law_version_before) &&
                       rec.unrelated_state_preserved && rec.no_reset_confirmed;
        interventions.push_back(rec);
        iv_law_done = true;
    };

    auto apply_iv_cadence = [&]() {
        if (iv_cadence_done) return;
        CompactSummaryV2 cs_before{};
        engine.query_compact_summary(cs_before);
        const uint32_t nodes_before = cs_nodes(cs_before);
        const uint32_t trajs_before = cs_trajs(cs_before);
        const double nt_before = cs_before.native_time;
        const uint32_t lv_before = cs_before.law_version;
        const float r0_cad_before = cs_before.regions[0].cadence_rate;

        ControlDeltaPacket delta{};
        delta.sequence_id = ctrl_delta_seq++;
        delta.apply_mask = CTRL_REGION_PATCHES;
        delta.region_patch_count = 1u;
        RegionControlPatch& rp = delta.region_patches[0];
        rp.region_id = 2u;
        rp.field_mask = RPATCH_CADENCE_RATE;
        rp.cadence_rate = 2.0f;
        engine.apply_control_delta(delta);

        CompactSummaryV2 cs_after{};
        engine.query_compact_summary(cs_after);
        InterventionRecord rec{};
        rec.type = "set_region_cadence";
        rec.detail = "region=2 cadence_rate=2.0";
        rec.applied = true;
        rec.law_version_before = lv_before;
        rec.law_version_after = cs_after.law_version;
        rec.unrelated_state_preserved = (std::fabs(cs_after.regions[0].cadence_rate - r0_cad_before) < 1e-6f);
        rec.no_reset_confirmed = (cs_after.native_time >= nt_before) &&
                                 (cs_nodes(cs_after) == nodes_before) &&
                                 (cs_trajs(cs_after) == trajs_before);
        rec.verified = (std::fabs(cs_after.regions[2].cadence_rate - 2.0f) < 1e-5f) &&
                       rec.unrelated_state_preserved && rec.no_reset_confirmed;
        interventions.push_back(rec);
        iv_cadence_done = true;
    };

    auto apply_iv_freeze = [&]() {
        if (iv_freeze_done) return;
        CompactSummaryV2 cs_before{};
        engine.query_compact_summary(cs_before);
        const uint32_t nodes_before = cs_nodes(cs_before);
        const uint32_t trajs_before = cs_trajs(cs_before);
        const double nt_before = cs_before.native_time;
        const uint32_t lv_before = cs_before.law_version;
        const float r0_cad_before = cs_before.regions[0].cadence_rate;
        const uint32_t r0_fm_before = engine.state().regions[0].freeze_mask;
        const uint32_t r3_fm_new = engine.state().regions[3].freeze_mask | FREEZE_MORPHO_TOPO;

        ControlDeltaPacket delta{};
        delta.sequence_id = ctrl_delta_seq++;
        delta.apply_mask = CTRL_REGION_PATCHES;
        delta.region_patch_count = 1u;
        RegionControlPatch& rp = delta.region_patches[0];
        rp.region_id = 3u;
        rp.field_mask = RPATCH_FREEZE_MASK;
        rp.freeze_mask = r3_fm_new;
        engine.apply_control_delta(delta);

        CompactSummaryV2 cs_after{};
        engine.query_compact_summary(cs_after);
        InterventionRecord rec{};
        rec.type = "set_freeze_mask";
        rec.detail = "region=3 set FREEZE_MORPHO_TOPO";
        rec.applied = true;
        rec.law_version_before = lv_before;
        rec.law_version_after = cs_after.law_version;
        rec.unrelated_state_preserved = (engine.state().regions[0].freeze_mask == r0_fm_before) &&
                                        ((engine.state().regions[1].freeze_mask & FREEZE_MORPHO_TOPO) == 0u) &&
                                        ((engine.state().regions[2].freeze_mask & FREEZE_MORPHO_TOPO) == 0u) &&
                                        (std::fabs(cs_after.regions[0].cadence_rate - r0_cad_before) < 1e-6f);
        rec.no_reset_confirmed = (cs_after.native_time >= nt_before) &&
                                 (cs_nodes(cs_after) == nodes_before) &&
                                 (cs_trajs(cs_after) == trajs_before);
        rec.verified = ((engine.state().regions[3].freeze_mask & FREEZE_MORPHO_TOPO) != 0u) &&
                       rec.unrelated_state_preserved && rec.no_reset_confirmed;
        interventions.push_back(rec);
        iv_freeze_done = true;
    };

    auto apply_iv_mod = [&]() {
        if (iv_mod_done) return;
        CompactSummaryV2 cs_before{};
        engine.query_compact_summary(cs_before);
        const uint32_t nodes_before = cs_nodes(cs_before);
        const uint32_t trajs_before = cs_trajs(cs_before);
        const double nt_before = cs_before.native_time;
        const uint32_t lv_before = cs_before.law_version;
        const float r0_mix0_before = cs_before.regions[0].law_mix[0];

        ControlDeltaPacket delta{};
        delta.sequence_id = ctrl_delta_seq++;
        delta.apply_mask = CTRL_GLOBAL_MOD;
        delta.global_mod_override = 1.35f;
        engine.apply_control_delta(delta);

        CompactSummaryV2 cs_after{};
        engine.query_compact_summary(cs_after);
        InterventionRecord rec{};
        rec.type = "set_modulation";
        rec.detail = "global_mod_override=1.35";
        rec.applied = true;
        rec.law_version_before = lv_before;
        rec.law_version_after = cs_after.law_version;
        rec.unrelated_state_preserved = (engine.state().regions[1].investigator_fixed == 1u) &&
                                        (std::fabs(cs_after.regions[2].cadence_rate - 2.0f) < 1e-5f) &&
                                        (std::fabs(cs_after.regions[0].law_mix[0] - r0_mix0_before) < 1e-6f);
        rec.no_reset_confirmed = (cs_after.native_time >= nt_before) &&
                                 (cs_nodes(cs_after) == nodes_before) &&
                                 (cs_trajs(cs_after) == trajs_before);
        rec.verified = (std::fabs(engine.state().cfg.global_mod_override - 1.35f) < 1e-6f) &&
                       rec.unrelated_state_preserved && rec.no_reset_confirmed;
        interventions.push_back(rec);
        iv_mod_done = true;
    };

    auto apply_iv_unfreeze = [&]() {
        if (iv_unfreeze_done) return;
        CompactSummaryV2 cs_before{};
        engine.query_compact_summary(cs_before);
        const uint32_t nodes_before = cs_nodes(cs_before);
        const uint32_t trajs_before = cs_trajs(cs_before);
        const double nt_before = cs_before.native_time;
        const uint32_t lv_before = cs_before.law_version;
        const uint32_t r3_fm_clear = engine.state().regions[3].freeze_mask & ~FREEZE_MORPHO_TOPO;

        ControlDeltaPacket delta{};
        delta.sequence_id = ctrl_delta_seq++;
        delta.apply_mask = CTRL_REGION_PATCHES;
        delta.region_patch_count = 1u;
        RegionControlPatch& rp = delta.region_patches[0];
        rp.region_id = 3u;
        rp.field_mask = RPATCH_FREEZE_MASK;
        rp.freeze_mask = r3_fm_clear;
        engine.apply_control_delta(delta);

        CompactSummaryV2 cs_after{};
        engine.query_compact_summary(cs_after);
        InterventionRecord rec{};
        rec.type = "clear_freeze_mask";
        rec.detail = "region=3 clear FREEZE_MORPHO_TOPO";
        rec.applied = true;
        rec.law_version_before = lv_before;
        rec.law_version_after = cs_after.law_version;
        rec.unrelated_state_preserved = (engine.state().regions[1].investigator_fixed == 1u) &&
                                        (std::fabs(engine.state().cfg.global_mod_override - 1.35f) < 1e-6f) &&
                                        (std::fabs(cs_after.regions[2].cadence_rate - 2.0f) < 1e-5f);
        rec.no_reset_confirmed = (cs_after.native_time >= nt_before) &&
                                 (cs_nodes(cs_after) == nodes_before) &&
                                 (cs_trajs(cs_after) == trajs_before);
        rec.verified = ((engine.state().regions[3].freeze_mask & FREEZE_MORPHO_TOPO) == 0u) &&
                       rec.unrelated_state_preserved && rec.no_reset_confirmed;
        interventions.push_back(rec);
        iv_unfreeze_done = true;
    };

    auto t_start = std::chrono::steady_clock::now();
    auto phase_t_start = t_start;
    int cur_phase = -1;
    bool silence2_active = false;
    uint64_t silence2_ops_start = 0;
    auto silence2_t_start = t_start;

    auto enter_phase = [&](int new_phase, std::chrono::steady_clock::time_point now) {
        if (cur_phase >= 0 && cur_phase < 5 && !pmetrics[cur_phase].exited) {
            // Ensure Phase D completes all interventions before exiting
            if (cur_phase == PHASE_D) {
                apply_iv_law();
                apply_iv_cadence();
                apply_iv_freeze();
                apply_iv_mod();
                apply_iv_unfreeze();
            }
            CompactSummaryV2 cs{};
            engine.query_compact_summary(cs);
            pmetrics[cur_phase].wall_sec += std::chrono::duration<double>(now - phase_t_start).count();
            pmetrics[cur_phase].ops_end = cs.total_ops_executed;
            pmetrics[cur_phase].acts_end = cs_acts(cs);
            pmetrics[cur_phase].traj_len_end = cs_top_traj_len(cs);
            pmetrics[cur_phase].weak_end = cs.weak_forks_spawned;
            pmetrics[cur_phase].exited = true;
        }
        cur_phase = new_phase;
        phase_t_start = now;
        if (cur_phase >= 0 && cur_phase < 5) {
            CompactSummaryV2 cs{};
            engine.query_compact_summary(cs);
            pmetrics[cur_phase].entered = true;
            pmetrics[cur_phase].ops_start = cs.total_ops_executed;
            pmetrics[cur_phase].acts_start = cs_acts(cs);
            pmetrics[cur_phase].traj_len_start = cs_top_traj_len(cs);
            pmetrics[cur_phase].weak_start = cs.weak_forks_spawned;
        }
        if (cur_phase == PHASE_C) {
            world.reversal_active = true;
        }
    };

    // Main non-episodic wall-clock developmental loop
    while (true) {
        auto now = std::chrono::steady_clock::now();
        const double elapsed = std::chrono::duration<double>(now - t_start).count();
        if (elapsed >= opts.wall_sec) break;
        const double frac = elapsed / opts.wall_sec;

        int target_phase = PHASE_A;
        if (frac < 0.25) target_phase = PHASE_A;
        else if (frac < 0.45) target_phase = PHASE_B;
        else if (frac < 0.70) target_phase = PHASE_C;
        else if (frac < 0.85) target_phase = PHASE_D;
        else target_phase = PHASE_E;

        if (target_phase != cur_phase) {
            enter_phase(target_phase, now);
        }

        total_steps++;
        pmetrics[cur_phase].steps++;

        if (cur_phase == PHASE_A) {
            // Familiar experience (Stages 1-2)
            double u = sched_rng.uniform01();
            WorldStep ws{};
            if (u < 0.55) {
                ws = world.step_conditional(sched_rng.randint(0, 8), sched_rng.randint(0, 4),
                                            TrialKind::CONDITIONAL_SEEN, false);
            } else if (u < 0.80) {
                ws = world.step_conditional(sched_rng.randint(0, 4), sched_rng.randint(0, 2),
                                            TrialKind::FAMILIAR_REDUNDANT, false);
            } else if (u < 0.92) {
                ws = world.step_ambiguous(sched_rng.randint(0, 8), true);
            } else {
                ws = world.step_quiet();
                pmetrics[cur_phase].quiet_steps++;
            }
            execute_sensory_step(ws, true, &familiar_mse);
        } else if (cur_phase == PHASE_B) {
            // Prolonged TRUE sensory silence (I_ext = 0): ZERO external sensory packets!
            total_quiet_steps++;
            pmetrics[cur_phase].quiet_steps++;
            engine.advance_native_work(8u);
        } else if (cur_phase == PHASE_C) {
            // Novel / contextual / contradictory + rare 4x salience exceptions
            WorldStep ws{};
            if (traj_ep_idx < 3) {
                ws = traj_ep[traj_ep_idx++];
            } else {
                double u = sched_rng.uniform01();
                if (u < 0.12) {
                    ws = world.step_rare_exception(false);
                } else if (u < 0.35) {
                    int branch = sched_rng.randint(0, 2);
                    bool contradict = (sched_rng.uniform01() < 0.50);
                    traj_ep = world.generate_trajectory_episode(branch, contradict, false);
                    traj_ep_idx = 1;
                    ws = traj_ep[0];
                } else if (u < 0.65) {
                    // Held-out compositional entities (8..11) and contexts (0..5)
                    int e = sched_rng.randint(8, 12);
                    int c = sched_rng.randint(0, 6);
                    bool held = (sched_rng.uniform01() < 0.25);
                    ws = world.step_conditional(e, c, held ? TrialKind::COMP_HELDOUT : TrialKind::COMP_TRAIN, held);
                } else if (u < 0.85) {
                    // Reversal context 1 (flipped!)
                    ws = world.step_conditional(sched_rng.randint(0, 8), 1, TrialKind::REVERSAL_ACTIVE, false);
                } else {
                    ws = world.step_noise_distractor();
                }
            }
            execute_sensory_step(ws, false, &novel_mse);
        } else if (cur_phase == PHASE_D) {
            // Live Vivarium typed interventions mid-flight WITHOUT restart/reset
            if (frac >= 0.70 && !iv_law_done) apply_iv_law();
            if (frac >= 0.735 && !iv_cadence_done) apply_iv_cadence();
            if (frac >= 0.765 && !iv_freeze_done) apply_iv_freeze();
            if (frac >= 0.795 && !iv_mod_done) apply_iv_mod();
            if (frac >= 0.825 && !iv_unfreeze_done) apply_iv_unfreeze();

            WorldStep ws = world.step_conditional(sched_rng.randint(0, 8), sched_rng.randint(0, 4),
                                                  TrialKind::CONDITIONAL_SEEN, false);
            execute_sensory_step(ws, false, nullptr);
        } else {
            // Phase E: Second prolonged silence (0.85..0.93) + familiar retention check (0.93..1.00)
            if (frac < 0.93) {
                if (!silence2_active) {
                    silence2_active = true;
                    CompactSummaryV2 cs{};
                    engine.query_compact_summary(cs);
                    silence2_ops_start = cs.total_ops_executed;
                    silence2_t_start = now;
                }
                total_quiet_steps++;
                pmetrics[cur_phase].quiet_steps++;
                engine.advance_native_work(8u);
            } else {
                if (silence2_active) {
                    CompactSummaryV2 cs{};
                    engine.query_compact_summary(cs);
                    silence2_ops = (cs.total_ops_executed >= silence2_ops_start)
                                       ? (cs.total_ops_executed - silence2_ops_start)
                                       : 0ULL;
                    silence2_wall_sec = std::chrono::duration<double>(now - silence2_t_start).count();
                    silence2_active = false;
                }
                // Familiar retention cues on unflipped contexts (0, 2, 3)
                static constexpr int kUnflippedCtxs[3] = {0, 2, 3};
                int c = kUnflippedCtxs[sched_rng.randint(0, 3)];
                WorldStep ws = world.step_conditional(sched_rng.randint(0, 8), c,
                                                      TrialKind::REVERSAL_UNFLIPPED, false);
                execute_sensory_step(ws, false, &retention_mse);
            }
        }

        if (elapsed >= next_snap_sec) {
            capture_snapshot(elapsed, cur_phase);
            next_snap_sec += snap_interval;
        }
    }

    auto t_end = std::chrono::steady_clock::now();
    const double total_wall_sec = std::chrono::duration<double>(t_end - t_start).count();

    // Finalize silence2 if loop ended during silence2 (compact summary, ZERO full sync)
    if (silence2_active) {
        CompactSummaryV2 cs{};
        engine.query_compact_summary(cs);
        silence2_ops = (cs.total_ops_executed >= silence2_ops_start)
                           ? (cs.total_ops_executed - silence2_ops_start)
                           : 0ULL;
        silence2_wall_sec = std::chrono::duration<double>(t_end - silence2_t_start).count();
        silence2_active = false;
    }

    // Close out final phase (and ensure all Phase D interventions ran even on ultra-short runs)
    if (!iv_law_done) apply_iv_law();
    if (!iv_cadence_done) apply_iv_cadence();
    if (!iv_freeze_done) apply_iv_freeze();
    if (!iv_mod_done) apply_iv_mod();
    if (!iv_unfreeze_done) apply_iv_unfreeze();

    if (cur_phase >= 0 && cur_phase < 5 && !pmetrics[cur_phase].exited) {
        CompactSummaryV2 cs{};
        engine.query_compact_summary(cs);
        pmetrics[cur_phase].wall_sec += std::chrono::duration<double>(t_end - phase_t_start).count();
        pmetrics[cur_phase].ops_end = cs.total_ops_executed;
        pmetrics[cur_phase].acts_end = cs_acts(cs);
        pmetrics[cur_phase].traj_len_end = cs_top_traj_len(cs);
        pmetrics[cur_phase].weak_end = cs.weak_forks_spawned;
        pmetrics[cur_phase].exited = true;
    }

    // Single explicit Phase E SC19V3 checkpoint boundary full-arena D2H sync
    sync_d2h_counted();

    // Final snapshot & developmental health metrics
    const ContinuumV2State& final_st = engine.state();
    const StateScan final_scan = scan_state(final_st);
    const double eff_rank_end = compute_geom_eff_rank(final_st);
    const double gini_end = compute_retrieval_gini(final_st);
    uint64_t final_h2d = 0, final_d2h = 0;
    read_transfer_bytes(engine, bh, final_h2d, final_d2h);
    peak_rss_mb = std::max(peak_rss_mb, get_rss_mb());

    // Verify pinned sentinel m_snap immutability
    bool sentinel_msnap_ok = false;
    if (seeded.sentinel_act_id != 0) {
        Handle64 ah{};
        if (final_st.resolve_act_handle(seeded.sentinel_act_id, ah)) {
            sentinel_msnap_ok = true;
            for (uint32_t m = 0; m < D_MOD_V2; ++m) {
                if (std::fabs(final_st.act_pages[ah.page_idx].m_snap[ah.slot_idx][m] - seeded.sentinel_msnap[m]) > 1e-6f) {
                    sentinel_msnap_ok = false;
                }
            }
        }
    }

    // ========================================================================
    // Phase E Closeout: SC19V3 Save / Restore + 20-Step Continuation
    // ========================================================================
    CheckpointReport ckpt{};
    ckpt.path = "/tmp/so19_stress_" + std::to_string(static_cast<long>(getpid())) + ".bin";
    try {
        so19viv::ByteWriter cw, mw;
        serialize_continuum_v3_core(final_st, cw);
        serialize_continuum_v3_morpho(final_st, mw);

        so19viv::Sc19MorphologyMeta meta{};
        meta.node_count = final_scan.nodes;
        meta.edge_count = final_scan.edges;
        meta.effective_rank = static_cast<float>(eff_rank_end);

        std::vector<uint8_t> env = wrap_sc19_v3_checkpoint(
            final_st, cw.buf, mw.buf, meta, SC19_SUBSTRATE_CONTINUUM_V2, total_steps);
        ckpt.bin_bytes = env.size();
        {
            std::ofstream ofs(ckpt.path, std::ios::binary | std::ios::trunc);
            if (!ofs) throw std::runtime_error("Failed to open checkpoint for write: " + ckpt.path);
            ofs.write(reinterpret_cast<const char*>(env.data()), static_cast<std::streamsize>(env.size()));
            if (!ofs) throw std::runtime_error("Failed to write checkpoint bytes");
        }
        ckpt.sc19v3_save_ok = true;

        std::vector<uint8_t> raw = so19viv::read_file_bytes(ckpt.path);
        Sc19V3Unwrapped u = unwrap_sc19_v3_checkpoint(raw, SC19_SUBSTRATE_CONTINUUM_V2);

        ContinuumV2Engine restored_engine;
        ContinuumV2State& rst = restored_engine.mutable_state();
        so19viv::ByteReader cr(u.core_payload.data(), u.core_payload.size());
        deserialize_continuum_v3_core(cr, rst);
        so19viv::ByteReader mr(u.morpho_payload.data(), u.morpho_payload.size());
        deserialize_continuum_v3_morpho(mr, rst, true);
        ckpt.sc19v3_restore_ok = true;

        std::string id_err;
        ckpt.id_maps_ok = verify_id_maps_v3(rst, id_err);

        const StateScan rscan = scan_state(rst);
        ckpt.state_preserved_ok =
            (rscan.nodes == final_scan.nodes) &&
            (rscan.edges == final_scan.edges) &&
            (rscan.live_acts == final_scan.live_acts) &&
            (rscan.trajs == final_scan.trajs) &&
            (rst.law_version == final_st.law_version) &&
            (rst.geom_version == final_st.geom_version) &&
            (std::fabs(rst.native_time - final_st.native_time) < 1e-9);

        // Bind restored engine to backend and run 20 continuation steps
        restored_engine.set_backend(bh.ptr.get());
        bh.ptr->sync_host_to_device();
        const uint64_t cont_ops_before = restored_engine.state().stats.total_ops_executed;
        for (uint32_t k = 0; k < ckpt.continuation_steps; ++k) {
            if ((k % 4u) == 0u) {
                WorldStep ws = world.step_conditional(static_cast<int>(k % 8u), 0, TrialKind::CONDITIONAL_SEEN, false);
                const double ev_t = restored_engine.state().native_time + 1.0;
                const uint64_t cid = restored_engine.mutable_state().allocate_host_logical_id();
                AgentPrediction pr{};
                bool pr_ready = false;
                restored_engine.predict_for_sensory_event(ws.input.x_obs, ws.input.c_obs, true, cid, pr, ev_t, 0ULL, &pr_ready);
                if (!pr_ready) restored_engine.resume_pending_prediction(cid, pr, 4u);
                if (ws.input.has_consequence) {
                    restored_engine.ground_sensory_outcome(cid, ws.input.y_obs, ws.input.consequence_mag, true);
                }
            }
            restored_engine.advance_native_work(4u);
        }
        restored_engine.sync_for_host_boundary();
        const StateScan cont_scan = scan_state(restored_engine.state());
        ckpt.continuation_ops = (restored_engine.state().stats.total_ops_executed >= cont_ops_before)
                                    ? (restored_engine.state().stats.total_ops_executed - cont_ops_before)
                                    : 0ULL;
        ckpt.continuation_finite_ok = cont_scan.finite_ok;
    } catch (const std::exception& e) {
        ckpt.error = e.what();
    }
    // Clean up temporary checkpoint file (single file only)
    std::error_code rm_ec;
    std::filesystem::remove(ckpt.path, rm_ec);

    // ========================================================================
    // Assemble Honest Final JSON Summary
    // ========================================================================
    const double safe_wall = std::max(1e-9, total_wall_sec);
    const uint64_t total_ops = final_st.stats.total_ops_executed;
    const uint64_t net_new_acts = (final_scan.total_acts >= seeded.acts) ? (final_scan.total_acts - seeded.acts) : 0ULL;
    const uint64_t total_traj_adv = (final_scan.total_traj_len >= init_scan.total_traj_len)
                                        ? (final_scan.total_traj_len - init_scan.total_traj_len)
                                        : 0ULL;
    const int64_t net_new_nodes = static_cast<int64_t>(final_scan.nodes) - static_cast<int64_t>(seeded.nodes);
    const int64_t net_new_edges = static_cast<int64_t>(final_scan.edges) - static_cast<int64_t>(seeded.edges);
    const int64_t net_new_trajs = static_cast<int64_t>(final_scan.trajs) - static_cast<int64_t>(seeded.trajs);

    const uint64_t s1_ops = (pmetrics[PHASE_B].ops_end >= pmetrics[PHASE_B].ops_start)
                                ? (pmetrics[PHASE_B].ops_end - pmetrics[PHASE_B].ops_start)
                                : 0ULL;
    const uint64_t s1_acts = (pmetrics[PHASE_B].acts_end >= pmetrics[PHASE_B].acts_start)
                                 ? (pmetrics[PHASE_B].acts_end - pmetrics[PHASE_B].acts_start)
                                 : 0ULL;
    const uint64_t s1_forks = (pmetrics[PHASE_B].weak_end >= pmetrics[PHASE_B].weak_start)
                                  ? (pmetrics[PHASE_B].weak_end - pmetrics[PHASE_B].weak_start)
                                  : 0ULL;
    const double s1_ops_sec = (pmetrics[PHASE_B].wall_sec > 1e-9)
                                  ? (static_cast<double>(s1_ops) / pmetrics[PHASE_B].wall_sec)
                                  : 0.0;
    const double s2_ops_sec = (silence2_wall_sec > 1e-9)
                                  ? (static_cast<double>(silence2_ops) / silence2_wall_sec)
                                  : 0.0;

    const bool energy_collapse = (final_scan.active_trajs == 0) || (final_scan.mean_traj_energy < 0.02);
    const double pred_ready_rate = (pred_attempts > 0) ? (static_cast<double>(pred_ready_cnt) / pred_attempts) : 0.0;
    const double ground_accept_rate = (ground_attempts > 0) ? (static_cast<double>(ground_ok_cnt) / ground_attempts) : 0.0;

    std::ostringstream js;
    js << "{\n";
    js << "  \"tag\": \"" << json_esc(opts.tag) << "\",\n";
    js << "  \"backend\": \"" << json_esc(opts.backend) << "\",\n";
    js << "  \"device_name\": \"" << json_esc(bh.device_name) << "\",\n";
    js << "  \"det\": " << static_cast<int>(opts.det) << ",\n";
    js << "  \"seed\": " << opts.seed << ",\n";
    js << "  \"wall_sec_target\": " << json_f(opts.wall_sec) << ",\n";
    js << "  \"wall_sec_actual\": " << json_f(total_wall_sec) << ",\n";

    js << "  \"seeded_init\": {\n";
    js << "    \"nodes\": " << seeded.nodes << ",\n";
    js << "    \"active_nodes\": " << seeded.active_nodes << ",\n";
    js << "    \"edges\": " << seeded.edges << ",\n";
    js << "    \"acts\": " << seeded.acts << ",\n";
    js << "    \"trajs\": " << seeded.trajs << ",\n";
    js << "    \"frontier_size\": " << seeded.frontier_size << ",\n";
    js << "    \"dim_groups\": " << seeded.dim_groups << "\n";
    js << "  },\n";

    js << "  \"performance\": {\n";
    js << "    \"total\": {\n";
    js << "      \"steps\": " << total_steps << ",\n";
    js << "      \"ops_executed\": " << total_ops << ",\n";
    js << "      \"ops_per_sec\": " << json_f(static_cast<double>(total_ops) / safe_wall) << ",\n";
    js << "      \"acts_created\": " << net_new_acts << ",\n";
    js << "      \"acts_per_sec\": " << json_f(static_cast<double>(net_new_acts) / safe_wall) << ",\n";
    js << "      \"traj_advances\": " << total_traj_adv << ",\n";
    js << "      \"traj_adv_per_sec\": " << json_f(static_cast<double>(total_traj_adv) / safe_wall) << ",\n";
    js << "      \"ms_per_step\": " << json_f((total_wall_sec * 1000.0) / std::max<uint64_t>(1, total_steps)) << ",\n";
    js << "      \"h2d_mb\": " << json_f(static_cast<double>(final_h2d) / (1024.0 * 1024.0)) << ",\n";
    js << "      \"d2h_mb\": " << json_f(static_cast<double>(final_d2h) / (1024.0 * 1024.0)) << ",\n";
    js << "      \"host_sync_count\": " << host_sync_count << ",\n";
    js << "      \"peak_rss_mb\": " << json_f(peak_rss_mb) << "\n";
    js << "    },\n";
    js << "    \"per_phase\": {\n";
    for (int p = 0; p < 5; ++p) {
        const auto& pm = pmetrics[p];
        const double pw = std::max(1e-9, pm.wall_sec);
        const uint64_t pops = (pm.ops_end >= pm.ops_start) ? (pm.ops_end - pm.ops_start) : 0ULL;
        const uint64_t pacts = (pm.acts_end >= pm.acts_start) ? (pm.acts_end - pm.acts_start) : 0ULL;
        const uint64_t ptadv = (pm.traj_len_end >= pm.traj_len_start) ? (pm.traj_len_end - pm.traj_len_start) : 0ULL;
        js << "      \"" << phase_name(p) << "\": {"
           << "\"wall_sec\":" << json_f(pm.wall_sec)
           << ",\"steps\":" << pm.steps
           << ",\"ops\":" << pops
           << ",\"ops_per_sec\":" << json_f(pm.entered ? static_cast<double>(pops) / pw : 0.0)
           << ",\"acts_per_sec\":" << json_f(pm.entered ? static_cast<double>(pacts) / pw : 0.0)
           << ",\"traj_adv_per_sec\":" << json_f(pm.entered ? static_cast<double>(ptadv) / pw : 0.0)
           << ",\"ms_per_step\":" << json_f(pm.steps > 0 ? (pm.wall_sec * 1000.0) / static_cast<double>(pm.steps) : 0.0)
           << ",\"quiet_steps\":" << pm.quiet_steps
           << "}" << (p < 4 ? "," : "") << "\n";
    }
    js << "    }\n";
    js << "  },\n";

    js << "  \"growth\": {\n";
    js << "    \"seeded_nodes\": " << seeded.nodes << ",\n";
    js << "    \"seeded_edges\": " << seeded.edges << ",\n";
    js << "    \"seeded_acts\": " << seeded.acts << ",\n";
    js << "    \"seeded_trajs\": " << seeded.trajs << ",\n";
    js << "    \"final_nodes\": " << final_scan.nodes << ",\n";
    js << "    \"final_active_nodes\": " << final_scan.active_nodes << ",\n";
    js << "    \"final_edges\": " << final_scan.edges << ",\n";
    js << "    \"final_acts\": " << final_scan.total_acts << ",\n";
    js << "    \"final_trajs\": " << final_scan.trajs << ",\n";
    js << "    \"spontaneous_growth\": {\n";
    js << "      \"net_new_nodes\": " << net_new_nodes << ",\n";
    js << "      \"net_new_edges\": " << net_new_edges << ",\n";
    js << "      \"net_new_acts\": " << net_new_acts << ",\n";
    js << "      \"net_new_trajs\": " << net_new_trajs << "\n";
    js << "    },\n";
    js << "    \"morpho_commits\": " << final_st.stats.morpho_proposals_committed << ",\n";
    js << "    \"cold_summaries_written\": " << final_st.stats.cold_summaries_written << ",\n";
    js << "    \"frontier_overflow_dropped\": " << final_st.stats.frontier_overflow_dropped << "\n";
    js << "  },\n";

    js << "  \"developmental_health\": {\n";
    js << "    \"silence1_ops\": " << s1_ops << ",\n";
    js << "    \"silence1_ops_per_sec\": " << json_f(s1_ops_sec) << ",\n";
    js << "    \"silence1_new_acts\": " << s1_acts << ",\n";
    js << "    \"silence1_new_forks\": " << s1_forks << ",\n";
    js << "    \"silence2_ops\": " << silence2_ops << ",\n";
    js << "    \"silence2_ops_per_sec\": " << json_f(s2_ops_sec) << ",\n";
    js << "    \"geom_eff_rank_start\": " << json_f(eff_rank_start) << ",\n";
    js << "    \"geom_eff_rank_end\": " << json_f(eff_rank_end) << ",\n";
    js << "    \"retrieval_gini_start\": " << json_f(gini_start) << ",\n";
    js << "    \"retrieval_gini_end\": " << json_f(gini_end) << ",\n";
    js << "    \"mean_traj_energy_start\": " << json_f(init_scan.mean_traj_energy) << ",\n";
    js << "    \"mean_traj_energy_end\": " << json_f(final_scan.mean_traj_energy) << ",\n";
    js << "    \"energy_collapse_detected\": " << (energy_collapse ? "true" : "false") << ",\n";
    js << "    \"familiar_mse\": " << json_f(familiar_mse.mean()) << ",\n";
    js << "    \"novel_mse\": " << json_f(novel_mse.mean()) << ",\n";
    js << "    \"retention_mse\": " << json_f(retention_mse.mean()) << ",\n";
    js << "    \"pred_ready_rate\": " << json_f(pred_ready_rate) << ",\n";
    js << "    \"ground_accept_rate\": " << json_f(ground_accept_rate) << ",\n";
    js << "    \"sentinel_msnap_ok\": " << (sentinel_msnap_ok ? "true" : "false") << ",\n";
    js << "    \"finite_ok\": " << (final_scan.finite_ok ? "true" : "false") << "\n";
    js << "  },\n";

    js << "  \"vivarium_interventions\": [\n";
    for (size_t i = 0; i < interventions.size(); ++i) {
        const auto& iv = interventions[i];
        js << "    {"
           << "\"type\":\"" << json_esc(iv.type) << "\""
           << ",\"detail\":\"" << json_esc(iv.detail) << "\""
           << ",\"applied\":" << (iv.applied ? "true" : "false")
           << ",\"law_version_before\":" << iv.law_version_before
           << ",\"law_version_after\":" << iv.law_version_after
           << ",\"unrelated_state_preserved\":" << (iv.unrelated_state_preserved ? "true" : "false")
           << ",\"verified\":" << (iv.verified ? "true" : "false")
           << ",\"no_reset\":" << (iv.no_reset_confirmed ? "true" : "false")
           << "}" << (i + 1 < interventions.size() ? "," : "") << "\n";
    }
    js << "  ],\n";

    js << "  \"checkpoint_continuation\": {\n";
    js << "    \"path\": \"" << json_esc(ckpt.path) << "\",\n";
    js << "    \"bin_bytes\": " << ckpt.bin_bytes << ",\n";
    js << "    \"sc19v3_save_ok\": " << (ckpt.sc19v3_save_ok ? "true" : "false") << ",\n";
    js << "    \"sc19v3_restore_ok\": " << (ckpt.sc19v3_restore_ok ? "true" : "false") << ",\n";
    js << "    \"id_maps_ok\": " << (ckpt.id_maps_ok ? "true" : "false") << ",\n";
    js << "    \"state_preserved_ok\": " << (ckpt.state_preserved_ok ? "true" : "false") << ",\n";
    js << "    \"continuation_steps\": " << ckpt.continuation_steps << ",\n";
    js << "    \"continuation_ops\": " << ckpt.continuation_ops << ",\n";
    js << "    \"continuation_finite_ok\": " << (ckpt.continuation_finite_ok ? "true" : "false") << ",\n";
    js << "    \"error\": \"" << json_esc(ckpt.error) << "\"\n";
    js << "  },\n";

    js << "  \"timeline\": [\n";
    for (size_t i = 0; i < timeline.size(); ++i) {
        const auto& s = timeline[i];
        js << "    {"
           << "\"elapsed_sec\":" << json_f(s.elapsed_sec)
           << ",\"phase\":\"" << json_esc(s.phase) << "\""
           << ",\"ticks\":" << s.ticks
           << ",\"native_time\":" << json_f(s.native_time)
           << ",\"ops_total\":" << s.ops_total
           << ",\"nodes\":" << s.nodes
           << ",\"active_nodes\":" << s.active_nodes
           << ",\"edges\":" << s.edges
           << ",\"acts\":" << s.acts
           << ",\"trajs\":" << s.trajs
           << ",\"weak_forks\":" << s.weak_forks
           << ",\"morpho_commits\":" << s.morpho_commits
           << ",\"quiet_steps\":" << s.quiet_steps
           << ",\"frontier_size\":" << s.frontier_size
           << ",\"h2d_bytes\":" << s.h2d_bytes
           << ",\"d2h_bytes\":" << s.d2h_bytes
           << ",\"rss_mb\":" << json_f(s.rss_mb)
           << ",\"geom_eff_rank\":" << json_f(s.geom_eff_rank)
           << ",\"retrieval_gini\":" << json_f(s.retrieval_gini)
           << ",\"mean_traj_energy\":" << json_f(s.mean_traj_energy)
           << ",\"mean_traj_priority\":" << json_f(s.mean_traj_priority)
           << ",\"pred_mse_ema\":" << json_f(s.pred_mse_ema)
           << ",\"finite_ok\":" << (s.finite_ok ? "true" : "false")
           << "}" << (i + 1 < timeline.size() ? "," : "") << "\n";
    }
    js << "  ]\n";
    js << "}\n";

    const std::string report_str = js.str();
    if (!opts.out_json.empty()) {
        std::filesystem::path out_p(opts.out_json);
        if (out_p.has_parent_path()) {
            std::error_code ec;
            std::filesystem::create_directories(out_p.parent_path(), ec);
        }
        std::ofstream ofs(opts.out_json, std::ios::trunc);
        if (!ofs) {
            throw std::runtime_error("Failed to open --out-json for write: " + opts.out_json);
        }
        ofs << report_str;
    }
    std::cout << report_str;
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    try {
        StressOpts opts = parse_args(argc, argv);
        return run_stress_probe(opts);
    } catch (const std::exception& e) {
        std::cerr << "[so19_stress_probe ERROR] " << e.what() << "\n";
        return 1;
    }
}
