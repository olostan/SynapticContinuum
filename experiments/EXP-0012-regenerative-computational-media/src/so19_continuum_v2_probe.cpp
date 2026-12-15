// ============================================================================
// SynapticContinuum — SO-19 ContinuumCore v2 Cross-Backend Differential &
// Scaling Probe (CPU_REF / CUDA_GPU / METAL_GPU)
// ============================================================================
#include "so19_morpho_world.hpp"
#include "continuum/continuum_arena.hpp"
#include "continuum/continuum_math_common.hpp"
#include "continuum/continuum_v2_engine.hpp"
#include "continuum/backends/backend_cpu.hpp"
#include "continuum/backends/backend_cuda.hpp"
#include "continuum/backends/backend_metal.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <sys/resource.h>

#if defined(SC_ENABLE_CUDA)
#include <cuda_runtime.h>
#endif

namespace {

using namespace so19;
using namespace so19::continuum::v2;

struct ProbeOpts {
    std::string mode = "diff";      // diff | bench
    std::string backend = "cpu";    // cpu | cuda | metal
    std::string scale = "small";    // small | medium | large
    uint8_t det = 1;
    int ticks = 120;
    int cuda_device = 0;
    uint32_t nodes_override = 0;
};

ProbeOpts parse_args(int argc, char** argv) {
    ProbeOpts o;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const std::string& f) -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("Missing value for " + f);
            return std::string(argv[++i]);
        };
        if (a == "--mode") o.mode = need(a);
        else if (a == "--backend") o.backend = need(a);
        else if (a == "--det") o.det = static_cast<uint8_t>(std::stoi(need(a)) ? 1 : 0);
        else if (a == "--scale") o.scale = need(a);
        else if (a == "--ticks") o.ticks = std::stoi(need(a));
        else if (a == "--cuda-device") o.cuda_device = std::stoi(need(a));
        else if (a == "--nodes") o.nodes_override = static_cast<uint32_t>(std::stoul(need(a)));
        else throw std::runtime_error("Unknown argument: " + a);
    }
    if (o.mode != "diff" && o.mode != "bench") throw std::runtime_error("Invalid --mode");
    if (o.backend != "cpu" && o.backend != "cuda" && o.backend != "metal") throw std::runtime_error("Invalid --backend");
    if (o.scale != "small" && o.scale != "medium" && o.scale != "large") throw std::runtime_error("Invalid --scale");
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

std::string json_arr(const float* p, uint32_t n) {
    std::ostringstream os;
    os << "[";
    for (uint32_t i = 0; i < n; ++i) {
        if (i) os << ",";
        os << json_f(p[i]);
    }
    os << "]";
    return os.str();
}

std::string json_esc(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 4);
    for (char c : s) {
        if (c == '"' || c == '\\') out.push_back('\\');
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

BackendHandle make_backend(const ProbeOpts& opts) {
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

struct SimpleWorldDriver {
    MorphoWorld world;
    so19::Rng sched_rng;
    int64_t tick = 0;

    void init(uint64_t seed) {
        world = MorphoWorld(seed);
        sched_rng = so19::Rng(seed + 10000ULL);
        tick = 0;
    }

    WorldStep next_step() {
        tick++;
        double u = sched_rng.uniform01();
        if (tick % 12 == 0) return world.step_quiet();
        if (u < 0.15) {
            return world.step_conditional(sched_rng.randint(0, 4), sched_rng.randint(0, 2),
                                          TrialKind::FAMILIAR_REDUNDANT, false);
        }
        if (u < 0.30) {
            return world.step_ambiguous(sched_rng.randint(0, 8), true);
        }
        if (u < 0.40) {
            return world.step_rare_exception(false);
        }
        return world.step_conditional(sched_rng.randint(0, 8), sched_rng.randint(0, 4),
                                      TrialKind::CONDITIONAL_SEEN, false);
    }
};

struct StateCounts {
    uint32_t nodes = 0;
    uint32_t active_nodes = 0;
    uint32_t edges = 0;
    uint64_t total_activations = 0;
    uint64_t total_trajectories = 0;
    uint64_t total_traj_len = 0;
    bool finite_ok = true;
};

StateCounts scan_state(const ContinuumV2State& s) {
    StateCounts c{};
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
    uint64_t live_acts = 0;
    for (const auto& ap : s.act_pages) {
        for (uint32_t i = 0; i < ACT_PAGE_CAP; ++i) {
            if (ap.logical_id[i] == 0) continue;
            live_acts++;
            for (uint32_t m = 0; m < D_MOD_V2; ++m)
                if (!std::isfinite(ap.m_snap[i][m])) c.finite_ok = false;
        }
    }
    c.total_activations = live_acts + s.stats.hot_acts_reclaimed;
    for (const auto& tp : s.traj_pages) {
        for (uint32_t i = 0; i < TRAJ_PAGE_CAP; ++i) {
            if (tp.logical_id[i] == 0) continue;
            c.total_trajectories++;
            c.total_traj_len += tp.length[i];
        }
    }
    for (uint32_t r = 0; r < std::min<uint32_t>(s.active_region_count, MAX_REGIONS_V2); ++r) {
        for (uint32_t m = 0; m < D_MOD_V2; ++m)
            if (!std::isfinite(s.regions[r].mod_local[m])) c.finite_ok = false;
        for (uint32_t l = 0; l < NUM_LAWS_V2; ++l)
            if (!std::isfinite(s.regions[r].law_mix[l])) c.finite_ok = false;
    }
    return c;
}

void init_engine_det(ContinuumV2Engine& engine, uint64_t seed, const ResourceBudget& budget,
                     IContinuumBackend* backend, uint8_t det) {
    engine.init(seed, budget, nullptr);
    engine.mutable_state().cfg.deterministic_reduction = det;
    engine.set_backend(backend);
    backend->sync_host_to_device();
}

// ============================================================================
// MODE 1: Differential Verification (10-step trace + 1-step isolated check)
// ============================================================================
int run_diff(const ProbeOpts& opts) {
    constexpr uint64_t SEED = 130901ULL;
    BackendHandle bh = make_backend(opts);
    ContinuumV2Engine engine;
    ResourceBudget budget{};
    init_engine_det(engine, SEED, budget, bh.ptr.get(), opts.det);

    SimpleWorldDriver drv;
    drv.init(SEED);

    bool has_delayed = false;
    uint64_t delayed_corr_id = 0;
    std::array<float, D_OUT_V2> delayed_y{};
    float delayed_mag = 0.0f;

    for (int t = 1; t <= 10; ++t) {
        WorldStep ws{};
        bool do_delay_only = false;
        bool do_flush_delayed = false;
        if (t == 5 || t == 8) {
            ws = drv.world.step_quiet();
        } else if (t == 7) {
            ws = drv.world.step_rare_exception(false);
        } else if (t == 9) {
            ws = drv.world.step_ambiguous(0, true);
        } else {
            ws = drv.next_step();
            if (!ws.input.has_input) ws = drv.world.step_conditional(t % 8, t % 4, TrialKind::CONDITIONAL_SEEN, false);
        }
        if (t == 4) do_delay_only = true;
        if (t == 6 && has_delayed) do_flush_delayed = true;

        bool pred_ready = false;
        bool ground_ok = false;
        AgentPrediction pred{};

        if (do_flush_delayed) {
            ground_ok = engine.ground_sensory_outcome(delayed_corr_id, delayed_y, delayed_mag, false);
            has_delayed = false;
        }

        if (!ws.input.has_input) {
            engine.advance_native_work(4u);
        } else {
            const double ev_time = engine.state().native_time + 1.0;
            const uint64_t corr_id = engine.mutable_state().allocate_host_logical_id();
            const bool has_ctx = (detail::norm2_arr<D_CTX_V2>(ws.input.c_obs.data()) > 1e-6f);
            engine.predict_for_sensory_event(ws.input.x_obs, ws.input.c_obs, has_ctx,
                                             corr_id, pred, ev_time, 0ULL, &pred_ready);
            if (!pred_ready) {
                pred_ready = engine.resume_pending_prediction(corr_id, pred, 4u);
            }
            if (do_delay_only && ws.input.has_consequence) {
                has_delayed = true;
                delayed_corr_id = corr_id;
                delayed_y = ws.input.y_obs;
                delayed_mag = ws.input.consequence_mag;
                engine.advance_native_work(4u);
            } else {
                if (ws.input.has_consequence) {
                    bool g2 = engine.ground_sensory_outcome(corr_id, ws.input.y_obs, ws.input.consequence_mag, true);
                    ground_ok = ground_ok || g2;
                }
                engine.advance_native_work(8u);
            }
        }

        engine.sync_for_host_boundary();
        const ContinuumV2State& st = engine.state();
        const StateCounts sc = scan_state(st);
        const float* n0_y = (!st.node_pages.empty()) ? st.node_pages[0].y_proto[0] : nullptr;
        float zeros4[4]{};

        std::cout << "{\"record\":\"diff_tick\""
                  << ",\"backend\":\"" << opts.backend << "\""
                  << ",\"det\":" << static_cast<int>(opts.det)
                  << ",\"tick\":" << t
                  << ",\"native_time\":" << json_f(st.native_time)
                  << ",\"has_input\":" << (ws.input.has_input ? 1 : 0)
                  << ",\"pred_ready\":" << (pred_ready ? 1 : 0)
                  << ",\"grounding_accepted\":" << (ground_ok ? 1 : 0)
                  << ",\"nodes\":" << sc.nodes
                  << ",\"active_nodes\":" << sc.active_nodes
                  << ",\"edges\":" << sc.edges
                  << ",\"total_activations\":" << sc.total_activations
                  << ",\"total_trajectories\":" << sc.total_trajectories
                  << ",\"weak_forks_spawned\":" << st.stats.weak_forks_spawned
                  << ",\"total_ops_executed\":" << st.stats.total_ops_executed
                  << ",\"y_pred_1\":" << json_arr(pred.y_pred_1.data(), 4)
                  << ",\"y_pred_2\":" << json_arr(pred.y_pred_2.data(), 4)
                  << ",\"y_horizon2\":" << json_arr(pred.y_horizon2.data(), 4)
                  << ",\"p_mode1\":" << json_f(pred.p_mode1)
                  << ",\"uncertainty\":" << json_f(pred.uncertainty)
                  << ",\"priority\":" << json_f(pred.priority)
                  << ",\"reg0_mod\":" << json_arr(st.regions[0].mod_local, D_MOD_V2)
                  << ",\"reg0_phase_re\":" << json_f(st.regions[0].phase_re)
                  << ",\"reg0_law_mix\":" << json_arr(st.regions[0].law_mix, NUM_LAWS_V2)
                  << ",\"node0_y_proto\":" << json_arr(n0_y ? n0_y : zeros4, 4)
                  << ",\"pending_preds_bound\":" << st.stats.pending_preds_bound
                  << ",\"pending_preds_expired\":" << st.stats.pending_preds_expired
                  << ",\"morpho_sprouts\":" << st.stats.geom_gap_growth_triggers
                  << ",\"frontier_size\":" << st.frontier.size()
                  << "}\n";

        // Re-sync to device only if host ownership was taken by sync_for_host_boundary
        if (bh.ptr->kind() != BackendKind::CPU_REF) {
            bh.ptr->sync_host_to_device();
        }
    }

    // Isolated 1-step operator check: predict -> ground -> advance -> idle-to-next-ready
    {
        ContinuumV2Engine iso;
        init_engine_det(iso, SEED, budget, bh.ptr.get(), opts.det);
        MorphoWorld w(SEED);
        WorldStep ws = w.step_conditional(2, 1, TrialKind::CONDITIONAL_SEEN, false);
        AgentPrediction pred{};
        bool pred_ready = false;
        const uint64_t corr_id = iso.mutable_state().allocate_host_logical_id();
        const bool has_ctx = (detail::norm2_arr<D_CTX_V2>(ws.input.c_obs.data()) > 1e-6f);
        iso.predict_for_sensory_event(ws.input.x_obs, ws.input.c_obs, has_ctx,
                                      corr_id, pred, 1.0, 0ULL, &pred_ready);
        if (!pred_ready) pred_ready = iso.resume_pending_prediction(corr_id, pred, 4u);
        const bool g_ok = iso.ground_sensory_outcome(corr_id, ws.input.y_obs, ws.input.consequence_mag, true);
        const uint32_t adv_ops = iso.advance_native_work(4u);

        double nxt = 0.0;
        const bool has_nxt = bh.ptr->query_next_ready_time(nxt);
        uint32_t idle_ops = 0;
        if (has_nxt && nxt > iso.state().native_time) {
            iso.mutable_state().native_time = nxt;
            idle_ops = iso.advance_native_work(4u);
        } else {
            idle_ops = iso.run_explicit_host_quiet_maintenance();
        }
        iso.sync_for_host_boundary();
        const ContinuumV2State& st = iso.state();
        float zeros4[4]{};
        const float* n0_y = (!st.node_pages.empty()) ? st.node_pages[0].y_proto[0] : zeros4;
        const float* n0_e = (!st.node_pages.empty()) ? st.node_pages[0].embed[0] : zeros4;

        std::cout << "{\"record\":\"isolated_1step\""
                  << ",\"backend\":\"" << opts.backend << "\""
                  << ",\"det\":" << static_cast<int>(opts.det)
                  << ",\"pred_ready\":" << (pred_ready ? 1 : 0)
                  << ",\"grounding_accepted\":" << (g_ok ? 1 : 0)
                  << ",\"adv_ops\":" << adv_ops
                  << ",\"has_next_ready\":" << (has_nxt ? 1 : 0)
                  << ",\"next_ready_time\":" << json_f(nxt)
                  << ",\"idle_ops\":" << idle_ops
                  << ",\"total_ops_executed\":" << st.stats.total_ops_executed
                  << ",\"y_pred_1\":" << json_arr(pred.y_pred_1.data(), 4)
                  << ",\"y_pred_2\":" << json_arr(pred.y_pred_2.data(), 4)
                  << ",\"y_horizon2\":" << json_arr(pred.y_horizon2.data(), 4)
                  << ",\"p_mode1\":" << json_f(pred.p_mode1)
                  << ",\"uncertainty\":" << json_f(pred.uncertainty)
                  << ",\"priority\":" << json_f(pred.priority)
                  << ",\"reg0_mod\":" << json_arr(st.regions[0].mod_local, D_MOD_V2)
                  << ",\"reg0_phase_re\":" << json_f(st.regions[0].phase_re)
                  << ",\"reg0_law_mix\":" << json_arr(st.regions[0].law_mix, NUM_LAWS_V2)
                  << ",\"node0_y_proto\":" << json_arr(n0_y, 4)
                  << ",\"node0_embed\":" << json_arr(n0_e, 4)
                  << ",\"pending_preds_bound\":" << st.stats.pending_preds_bound
                  << ",\"frontier_size\":" << st.frontier.size()
                  << "}\n";
    }
    return 0;
}

// ============================================================================
// MODE 2: Matched-Scale Whole-Medium Benchmark
// ============================================================================
struct ScaleSpec {
    uint32_t target_nodes = 256;
    uint32_t target_trajs = 16;
    uint32_t dim_groups = 1;
    ResourceBudget budget{};
};

ScaleSpec get_scale_spec(const ProbeOpts& opts) {
    ScaleSpec sp{};
    if (opts.scale == "small") {
        sp.target_nodes = 256;
        sp.target_trajs = 16;
        sp.dim_groups = 1;
        sp.budget.max_node_pages = 8;
        sp.budget.max_act_pages = 16;
        sp.budget.max_traj_pages = 4;
        sp.budget.max_edge_pages = 16;
        sp.budget.max_dim_group_pages = 16;
        sp.budget.max_frontier_items = 1024;
    } else if (opts.scale == "medium") {
        sp.target_nodes = 2048;
        sp.target_trajs = 64;
        sp.dim_groups = 2;
        sp.budget.max_node_pages = 48;
        sp.budget.max_act_pages = 32;
        sp.budget.max_traj_pages = 8;
        sp.budget.max_edge_pages = 48;
        sp.budget.max_dim_group_pages = 96;
        sp.budget.max_frontier_items = 2048;
    } else {
        sp.target_nodes = 8192;
        sp.target_trajs = 128;
        sp.dim_groups = 2;
        sp.budget.max_node_pages = 160;
        sp.budget.max_act_pages = 64;
        sp.budget.max_traj_pages = 16;
        sp.budget.max_edge_pages = 128;
        sp.budget.max_dim_group_pages = 320;
        sp.budget.max_frontier_items = 4096;
    }
    if (opts.nodes_override > 0) {
        sp.target_nodes = std::min<uint32_t>(opts.nodes_override, 16384u);
        uint32_t need_pages = (sp.target_nodes + NODE_PAGE_CAP - 1u) / NODE_PAGE_CAP + 16u;
        sp.budget.max_node_pages = std::max(sp.budget.max_node_pages, need_pages);
        sp.budget.max_dim_group_pages = std::max(sp.budget.max_dim_group_pages, sp.budget.max_node_pages * sp.dim_groups);
        sp.budget.max_edge_pages = std::max(sp.budget.max_edge_pages, need_pages);
    }
    return sp;
}

void seed_matched_population(ContinuumV2State& st, const ScaleSpec& sp,
                             uint64_t& out_sentinel_act_id, std::array<float, D_MOD_V2>& out_sentinel_msnap) {
    const uint32_t n_seg = std::max(1u, std::min<uint32_t>(st.active_segment_count, MAX_SEGMENTS_V2));
    const uint32_t n_reg = std::max(1u, std::min<uint32_t>(st.active_region_count, MAX_REGIONS_V2));
    std::vector<uint64_t> node_ids;
    node_ids.reserve(sp.target_nodes);
    for (const auto& np : st.node_pages) {
        for (uint32_t s = 0; s < NODE_PAGE_CAP; ++s) {
            if (np.status[s] != static_cast<uint8_t>(NodeStatusV2::UNUSED)) node_ids.push_back(np.logical_id[s]);
        }
    }

    // 1. Seed active nodes deterministically across segments
    uint32_t seg_rr = 0;
    while (node_ids.size() < sp.target_nodes) {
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
        np.dim_group_count[sidx] = static_cast<uint8_t>(sp.dim_groups);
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
        for (uint32_t k = 0; k < D_LOCAL_TILE; ++k)
            for (uint32_t d = 0; d < D_OBS_V2; ++d)
                np.subspace[sidx][k][d] = (d == k) ? 1.0f : 0.0f;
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
    for (uint32_t seg = 0; seg < n_seg; ++seg) detail::refresh_segment_centroid(st, seg);

    // 2. Attach second DimGroupPage (32D) when requested
    if (sp.dim_groups > 1) {
        for (uint32_t pidx = 0; pidx < static_cast<uint32_t>(st.node_pages.size()); ++pidx) {
            if (st.dim_group_pages.size() >= st.budget.max_dim_group_pages) break;
            if (detail::find_dim_group_mut(st, pidx, 1) != nullptr) continue;
            DimGroupPage dg{};
            dg.group_id = 1;
            dg.node_page_idx = pidx;
            dg.geom_version = st.geom_version;
            dg.active_dims = DIM_TILE;
            for (uint32_t s = 0; s < NODE_PAGE_CAP; ++s) {
                for (uint32_t d = 0; d < DIM_TILE; ++d) {
                    dg.coords[s][d] = st.rng.uniform(-0.3f, 0.3f);
                    dg.diag_precision[s][d] = 1.0f;
                }
                if (st.node_pages[pidx].status[s] != static_cast<uint8_t>(NodeStatusV2::UNUSED)) {
                    st.node_pages[pidx].dim_group_count[s] = 2;
                }
            }
            st.dim_group_pages.push_back(dg);
        }
    }

    // 3. Seed directed edges (~2 per node, bounded by edge pages)
    const uint32_t target_edges = std::min<uint32_t>(
        static_cast<uint32_t>(node_ids.size()) * 2u,
        sp.budget.max_edge_pages * EDGE_PAGE_CAP / 2u);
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

    // 4. Seed concurrent active trajectories + grounded head activations (incl. m_snap sentinel)
    out_sentinel_act_id = 0;
    for (uint32_t t = 0; t < sp.target_trajs && !node_ids.empty(); ++t) {
        uint32_t tpidx = INVALID_U32, tsidx = INVALID_U32;
        uint32_t apidx = INVALID_U32, asidx = INVALID_U32;
        if (!detail::alloc_traj_slot(st, tpidx, tsidx)) break;
        if (!detail::alloc_act_slot(st, 0, apidx, asidx)) break;
        const uint64_t nid = node_ids[(t * 13u) % node_ids.size()];
        Handle64 nh{};
        if (!st.resolve_node_handle(nid, nh)) continue;
        const uint64_t tid = st.allocate_host_logical_id();
        const uint64_t aid = st.allocate_host_logical_id();
        const uint32_t seg = st.node_pages[nh.page_idx].segment_id[nh.slot_idx];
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
        ap.priority[asidx] = 0.5f;
        ap.credit_weight[asidx] = 1.0f;
        std::memcpy(ap.z_geom[asidx], st.node_pages[nh.page_idx].embed[nh.slot_idx], sizeof(float) * DIM_TILE);
        std::memcpy(ap.y_outcome[asidx], st.node_pages[nh.page_idx].y_proto[nh.slot_idx], sizeof(float) * D_OUT_V2);
        for (uint32_t m = 0; m < D_MOD_V2; ++m) ap.m_snap[asidx][m] = 0.125f * static_cast<float>((t + m) % 5u + 1u);
        ap.used_count++;
        uint32_t aflags = HFLAG_OBSERVED_IMMUT;
        if (out_sentinel_act_id == 0) {
            out_sentinel_act_id = aid;
            for (uint32_t m = 0; m < D_MOD_V2; ++m) out_sentinel_msnap[m] = ap.m_snap[asidx][m];
            aflags |= HFLAG_PINNED_EXCEPTION;
            ap.flags[asidx] |= (1u << 6); // pinned_exc
        }
        st.act_id_map.insert(Handle64{aid, apidx, asidx, 1u, aflags});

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
    }
}

int run_bench(const ProbeOpts& opts) {
    constexpr uint64_t SEED = 230919ULL;
    const ScaleSpec sp = get_scale_spec(opts);
    BackendHandle bh = make_backend(opts);
    ContinuumV2Engine engine;
    engine.init(SEED, sp.budget, nullptr);
    engine.mutable_state().cfg.deterministic_reduction = opts.det;

    uint64_t sentinel_act_id = 0;
    std::array<float, D_MOD_V2> sentinel_msnap{};
    seed_matched_population(engine.mutable_state(), sp, sentinel_act_id, sentinel_msnap);

    engine.set_backend(bh.ptr.get());
    bh.ptr->sync_host_to_device();
    if (bh.metal_raw != nullptr && !bh.metal_raw->device_caps().device_name.empty()) {
        bh.device_name = bh.metal_raw->device_caps().device_name;
    }

    const StateCounts init_sc = scan_state(engine.state());
    const uint64_t ops_start = engine.state().stats.total_ops_executed;
    const uint64_t acts_start = init_sc.total_activations;
    const uint64_t traj_len_start = init_sc.total_traj_len;
    const uint64_t weak_start = engine.state().stats.weak_forks_spawned;
    const uint64_t morpho_start = engine.state().stats.morpho_proposals_committed;

    SimpleWorldDriver drv;
    drv.init(SEED);

    int pred_attempts = 0, pred_ready_cnt = 0;
    int ground_attempts = 0, ground_ok_cnt = 0;
    int quiet_steps = 0;
    double primary_ema = 0.0;
    int metric_samples = 0;

    auto t0 = std::chrono::steady_clock::now();
    for (int t = 1; t <= opts.ticks; ++t) {
        WorldStep ws = drv.next_step();
        if (!ws.input.has_input) {
            quiet_steps++;
            engine.advance_native_work(4u);
            continue;
        }
        const double ev_time = engine.state().native_time + 1.0;
        const uint64_t corr_id = engine.mutable_state().allocate_host_logical_id();
        const bool has_ctx = (detail::norm2_arr<D_CTX_V2>(ws.input.c_obs.data()) > 1e-6f);
        AgentPrediction pred{};
        bool pred_ready = false;
        pred_attempts++;
        engine.predict_for_sensory_event(ws.input.x_obs, ws.input.c_obs, has_ctx,
                                         corr_id, pred, ev_time, 0ULL, &pred_ready);
        if (!pred_ready) pred_ready = engine.resume_pending_prediction(corr_id, pred, 4u);
        if (pred_ready) {
            pred_ready_cnt++;
            if (ws.truth.kind != TrialKind::NOISE_DISTRACTOR) {
                double sc = static_cast<double>(bimodal_best_cos(pred, ws.truth));
                primary_ema = (metric_samples == 0) ? sc : (0.96 * primary_ema + 0.04 * sc);
                metric_samples++;
            }
        }
        if (ws.input.has_consequence) {
            ground_attempts++;
            if (engine.ground_sensory_outcome(corr_id, ws.input.y_obs, ws.input.consequence_mag, true)) {
                ground_ok_cnt++;
            }
        }
        engine.advance_native_work(8u);
    }
    auto t1 = std::chrono::steady_clock::now();
    const double wall_sec = std::chrono::duration<double>(t1 - t0).count();

    uint64_t h2d_bytes = engine.state().stats.host_to_device_bytes;
    uint64_t d2h_bytes = engine.state().stats.device_to_host_bytes;
    engine.sync_for_host_boundary();
    if (bh.metal_raw != nullptr) {
        const AccountingStats& ds = bh.metal_raw->device_stats_snapshot();
        h2d_bytes = ds.host_to_device_bytes;
        d2h_bytes = ds.device_to_host_bytes;
    } else if (bh.cuda_raw != nullptr) {
        AccountingStats cs{};
        if (bh.cuda_raw->readback_stats(cs) == CudaBackendStatus::OK) {
            h2d_bytes = std::max(h2d_bytes, cs.host_to_device_bytes);
            d2h_bytes = std::max(d2h_bytes, cs.device_to_host_bytes);
        }
    }

    const ContinuumV2State& st = engine.state();
    const StateCounts final_sc = scan_state(st);
    bool m_snap_ok = false;
    if (sentinel_act_id != 0) {
        Handle64 ah{};
        if (st.resolve_act_handle(sentinel_act_id, ah)) {
            m_snap_ok = true;
            for (uint32_t m = 0; m < D_MOD_V2; ++m) {
                if (std::fabs(st.act_pages[ah.page_idx].m_snap[ah.slot_idx][m] - sentinel_msnap[m]) > 1e-6f) {
                    m_snap_ok = false;
                }
            }
        }
    }

    const uint64_t ops_exec = (st.stats.total_ops_executed >= ops_start) ? (st.stats.total_ops_executed - ops_start) : 0ULL;
    const uint64_t acts_created = (final_sc.total_activations >= acts_start) ? (final_sc.total_activations - acts_start) : 0ULL;
    const uint64_t traj_adv = (final_sc.total_traj_len >= traj_len_start) ? (final_sc.total_traj_len - traj_len_start) : 0ULL;
    const uint64_t weak_spawned = (st.stats.weak_forks_spawned >= weak_start) ? (st.stats.weak_forks_spawned - weak_start) : 0ULL;
    const uint64_t morpho_commits = (st.stats.morpho_proposals_committed >= morpho_start) ? (st.stats.morpho_proposals_committed - morpho_start) : 0ULL;
    const double pred_ready_rate = (pred_attempts > 0) ? (static_cast<double>(pred_ready_cnt) / pred_attempts) : 0.0;
    const double ground_accept_rate = (ground_attempts > 0) ? (static_cast<double>(ground_ok_cnt) / ground_attempts) : 0.0;
    const bool causal_ok = final_sc.finite_ok &&
                           (st.stats.frontier_overflow_dropped == 0) &&
                           m_snap_ok &&
                           (st.stats.pending_preds_bound > 0) &&
                           (pred_ready_rate > 0.0);

    const double safe_sec = std::max(1e-9, wall_sec);
    std::cout << "{\"backend\":\"" << opts.backend << "\""
              << ",\"device_name\":\"" << json_esc(bh.device_name) << "\""
              << ",\"det\":" << static_cast<int>(opts.det)
              << ",\"scale\":\"" << opts.scale << "\""
              << ",\"init_nodes\":" << init_sc.active_nodes
              << ",\"final_nodes\":" << final_sc.nodes
              << ",\"final_edges\":" << final_sc.edges
              << ",\"ticks\":" << opts.ticks
              << ",\"wall_sec\":" << json_f(wall_sec)
              << ",\"ms_per_tick\":" << json_f((wall_sec * 1000.0) / std::max(1, opts.ticks))
              << ",\"ops_executed\":" << ops_exec
              << ",\"ops_per_sec\":" << json_f(static_cast<double>(ops_exec) / safe_sec)
              << ",\"activations_created\":" << acts_created
              << ",\"acts_per_sec\":" << json_f(static_cast<double>(acts_created) / safe_sec)
              << ",\"traj_advances\":" << traj_adv
              << ",\"traj_adv_per_sec\":" << json_f(static_cast<double>(traj_adv) / safe_sec)
              << ",\"weak_forks_spawned\":" << weak_spawned
              << ",\"quiet_steps\":" << quiet_steps
              << ",\"morpho_commits\":" << morpho_commits
              << ",\"h2d_bytes\":" << h2d_bytes
              << ",\"d2h_bytes\":" << d2h_bytes
              << ",\"rss_mb\":" << json_f(get_rss_mb())
              << ",\"finite_ok\":" << (final_sc.finite_ok ? "true" : "false")
              << ",\"pred_ready_rate\":" << json_f(pred_ready_rate)
              << ",\"ground_accept_rate\":" << json_f(ground_accept_rate)
              << ",\"primary_metric\":" << json_f(primary_ema)
              << ",\"causal_invariants_ok\":" << (causal_ok ? "true" : "false")
              << "}\n";
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    try {
        ProbeOpts opts = parse_args(argc, argv);
        if (opts.mode == "diff") return run_diff(opts);
        return run_bench(opts);
    } catch (const std::exception& e) {
        std::cerr << "[so19_continuum_v2_probe ERROR] " << e.what() << "\n";
        return 1;
    }
}
