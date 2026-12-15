// ============================================================================
// SO-19 Vivarium v2 Common Infrastructure Verification & Parity Harness
// ============================================================================
// Exercises so19_vivarium_common.hpp + so19_morpho_world.hpp:
//   - --mode selftest      : Unit tests for SC19V2 envelope, RamTelemetryRing
//                            (4096 cap, Welford stats, dropped_records, gzip
//                            roundtrip), scratch isolation
//   - --mode run           : Persistent MorphoWorld-coupled dynamic-morphology run
//   - --mode qualify       : Bounded qualification check
//   - --mode verify-parity : Separate-OS-process 0.0 byte parity & neutrality
//   - --mode test-recovery : Fail-closed manifest/SC19V2 checks + SC19 controls
// ============================================================================

#include "so19_morpho_world.hpp"
#include "so19_vivarium_common.hpp"

#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace so19;
using namespace so19viv;

struct MorphoAgentState {
    uint64_t seed = 230001;
    int64_t tick = 0;
    int64_t exper_events = 0;
    int64_t quiet_ticks = 0;
    MorphoWorld world;
    Rng agent_rng;

    // Dynamic morphology state (variable-length across development!)
    std::vector<std::array<float, D_OBS>> node_proto;
    std::vector<std::array<float, D_OUT>> node_out;
    std::vector<std::pair<int32_t, int32_t>> edges;
    std::vector<float> edge_weights;
    int64_t num_splits = 0;
    int64_t num_merges = 0;
    int64_t num_prunes = 0;
    double mean_local_dim = 2.0;
    double effective_rank = 1.0;

    // Control & idempotency state
    Sc19ControlState ctrl;
    std::set<std::string> processed_cmd_ids;

    // Step metrics
    double last_mean_act = 0.0;
    double last_max_abs_act = 0.0;
    double last_weight_norm = 0.0;
    double last_primary_metric = 0.0;
    bool finite_ok = true;

    void init(uint64_t s) {
        seed = s;
        tick = 0;
        exper_events = 0;
        quiet_ticks = 0;
        world = MorphoWorld(seed);
        agent_rng = Rng(seed ^ 0x9e3779b97f4a7c15ULL);

        node_proto.resize(4);
        node_out.resize(4);
        for (int i = 0; i < 4; ++i) {
            for (int d = 0; d < D_OBS; ++d) node_proto[i][d] = agent_rng.normal(0.0f, 0.25f);
            normalize_inplace<D_OBS>(node_proto[i]);
            for (int o = 0; o < D_OUT; ++o) node_out[i][o] = agent_rng.normal(0.0f, 0.25f);
            normalize_inplace<D_OUT>(node_out[i]);
        }
        edges = {{0, 1}, {1, 2}, {2, 3}};
        edge_weights = {0.5f, 0.5f, 0.5f};
        num_splits = 0;
        num_merges = 0;
        num_prunes = 0;
        mean_local_dim = 2.0;
        effective_rank = 2.5;
        ctrl = Sc19ControlState{};
        processed_cmd_ids.clear();
        last_mean_act = 0.0;
        last_max_abs_act = 0.0;
        last_weight_norm = 1.5;
        last_primary_metric = 0.0;
        finite_ok = true;
    }

    Sc19MorphologyMeta morpho_meta() const {
        Sc19MorphologyMeta m;
        m.node_count = static_cast<uint32_t>(node_proto.size());
        m.edge_count = static_cast<uint32_t>(edges.size());
        m.mean_local_dim = mean_local_dim;
        m.effective_rank = effective_rank;
        m.num_splits = static_cast<uint64_t>(num_splits);
        m.num_merges = static_cast<uint64_t>(num_merges);
        m.num_prunes = static_cast<uint64_t>(num_prunes);
        m.active_law = ctrl.active_law;
        m.law_blend_alpha = ctrl.law_blend_alpha;
        m.tempo_vs_tau = ctrl.tempo_vs_tau;
        m.modulation_gain = ctrl.modulation_gain;
        m.plasticity_frozen = ctrl.plasticity_frozen;
        m.morphology_frozen = ctrl.morphology_frozen;
        return m;
    }

    std::vector<uint8_t> serialize_core() const {
        ByteWriter w;
        w.write_pod(seed);
        w.write_pod(tick);
        w.write_pod(exper_events);
        w.write_pod(quiet_ticks);
        w.write_pod(world.rng.s);
        w.write_pod(world.tick);
        w.write_pod(world.reversal_active);
        w.write_pod(world.reversed_ctx);
        w.write_pod(world.entity_factors);
        w.write_pod(world.entity_base_obs);
        w.write_pod(world.factor_obs_basis);
        w.write_pod(world.ctx_vecs);
        w.write_pod(world.W_ctx);
        w.write_pod(world.b_ctx);
        w.write_pod(world.rare_obs_cue);
        w.write_pod(world.rare_ctx_cue);
        w.write_pod(world.rare_outcome);
        w.write_pod(world.traj_prefix);
        w.write_pod(world.traj_mid);
        w.write_pod(world.traj_ctx);
        w.write_pod(world.traj_out);
        w.write_pod(world.traj_stage);
        w.write_pod(world.traj_branch);
        w.write_pod(world.traj_contradict);
        w.write_pod(agent_rng.s);
        ctrl.serialize(w);
        w.write_str_set(processed_cmd_ids);
        w.write_pod(last_mean_act);
        w.write_pod(last_max_abs_act);
        w.write_pod(last_weight_norm);
        w.write_pod(last_primary_metric);
        uint8_t fok = finite_ok ? 1 : 0;
        w.write_pod(fok);
        return w.buf;
    }

    std::vector<uint8_t> serialize_morpho() const {
        ByteWriter w;
        uint32_t nn = static_cast<uint32_t>(node_proto.size());
        w.write_pod(nn);
        if (nn > 0) {
            w.write_bytes(node_proto.data(), nn * sizeof(std::array<float, D_OBS>));
            w.write_bytes(node_out.data(), nn * sizeof(std::array<float, D_OUT>));
        }
        uint32_t ne = static_cast<uint32_t>(edges.size());
        w.write_pod(ne);
        if (ne > 0) {
            w.write_bytes(edges.data(), ne * sizeof(std::pair<int32_t, int32_t>));
            w.write_bytes(edge_weights.data(), ne * sizeof(float));
        }
        w.write_pod(num_splits);
        w.write_pod(num_merges);
        w.write_pod(num_prunes);
        w.write_pod(mean_local_dim);
        w.write_pod(effective_rank);
        return w.buf;
    }

    void deserialize(const Sc19Unwrapped& u) {
        ByteReader r(u.core_payload.data(), u.core_payload.size());
        r.read_pod(seed);
        r.read_pod(tick);
        r.read_pod(exper_events);
        r.read_pod(quiet_ticks);
        r.read_pod(world.rng.s);
        r.read_pod(world.tick);
        r.read_pod(world.reversal_active);
        r.read_pod(world.reversed_ctx);
        r.read_pod(world.entity_factors);
        r.read_pod(world.entity_base_obs);
        r.read_pod(world.factor_obs_basis);
        r.read_pod(world.ctx_vecs);
        r.read_pod(world.W_ctx);
        r.read_pod(world.b_ctx);
        r.read_pod(world.rare_obs_cue);
        r.read_pod(world.rare_ctx_cue);
        r.read_pod(world.rare_outcome);
        r.read_pod(world.traj_prefix);
        r.read_pod(world.traj_mid);
        r.read_pod(world.traj_ctx);
        r.read_pod(world.traj_out);
        r.read_pod(world.traj_stage);
        r.read_pod(world.traj_branch);
        r.read_pod(world.traj_contradict);
        r.read_pod(agent_rng.s);
        ctrl.deserialize(r);
        r.read_str_set(processed_cmd_ids);
        r.read_pod(last_mean_act);
        r.read_pod(last_max_abs_act);
        r.read_pod(last_weight_norm);
        r.read_pod(last_primary_metric);
        uint8_t fok = 1;
        r.read_pod(fok);
        finite_ok = (fok != 0);
        if (r.remaining() != 0) throw std::runtime_error("Trailing bytes in core payload");

        ByteReader mr(u.morpho_payload.data(), u.morpho_payload.size());
        uint32_t nn = 0;
        mr.read_pod(nn);
        if (nn > 65536) throw std::runtime_error("Invalid node count");
        node_proto.resize(nn);
        node_out.resize(nn);
        if (nn > 0) {
            mr.read_bytes(node_proto.data(), nn * sizeof(std::array<float, D_OBS>));
            mr.read_bytes(node_out.data(), nn * sizeof(std::array<float, D_OUT>));
        }
        uint32_t ne = 0;
        mr.read_pod(ne);
        if (ne > 1048576) throw std::runtime_error("Invalid edge count");
        edges.resize(ne);
        edge_weights.resize(ne);
        if (ne > 0) {
            mr.read_bytes(edges.data(), ne * sizeof(std::pair<int32_t, int32_t>));
            mr.read_bytes(edge_weights.data(), ne * sizeof(float));
        }
        mr.read_pod(num_splits);
        mr.read_pod(num_merges);
        mr.read_pod(num_prunes);
        mr.read_pod(mean_local_dim);
        mr.read_pod(effective_rank);
        if (mr.remaining() != 0) throw std::runtime_error("Trailing bytes in morpho payload");
    }

    std::string rng_sha256() const {
        ByteWriter w;
        w.write_pod(world.rng.s);
        w.write_pod(agent_rng.s);
        return Sha256::hash_hex(w.buf.data(), w.buf.size());
    }

    std::string envelope_sha256() const {
        auto env = wrap_sc19_envelope(SC19_SUBSTRATE_GENERIC, serialize_core(), serialize_morpho(), morpho_meta());
        return Sha256::hash_hex(env.data(), env.size());
    }

    void step() {
        tick++;
        WorldStep ws = (tick % 5 == 0)
            ? world.step_quiet()
            : world.step_conditional(static_cast<int>((tick / 5) % 8), static_cast<int>((tick / 7) % 4));

        if (!ws.input.has_input) {
            quiet_ticks++;
            last_mean_act *= 0.85;
            last_max_abs_act *= 0.90;
            return;
        }
        exper_events++;

        // Best matching prototype
        int best_i = 0;
        float best_sim = -1e9f;
        double act_sum = 0.0;
        double max_act = 0.0;
        for (size_t i = 0; i < node_proto.size(); ++i) {
            float s = dot<D_OBS>(node_proto[i], ws.input.x_obs) * static_cast<float>(ctrl.modulation_gain) +
                      static_cast<float>(ctrl.modulation_bias);
            double a = std::tanh(static_cast<double>(s));
            act_sum += std::abs(a);
            max_act = std::max(max_act, std::abs(a));
            if (s > best_sim) {
                best_sim = s;
                best_i = static_cast<int>(i);
            }
        }
        last_mean_act = node_proto.empty() ? 0.0 : (act_sum / static_cast<double>(node_proto.size()));
        last_max_abs_act = max_act;
        last_primary_metric = static_cast<double>(cosine_sim<D_OUT>(node_out[best_i], ws.truth.y_true_1));

        // Plasticity update unless frozen
        if (!ctrl.plasticity_frozen && ws.input.has_consequence) {
            double lr = 0.08 * ctrl.tempo_vs_tau * (1.0 - 0.3 * ctrl.law_blend_alpha);
            if (ctrl.active_law == "oja_bcm") lr *= 1.15;
            for (int d = 0; d < D_OBS; ++d) {
                node_proto[best_i][d] += static_cast<float>(lr) * (ws.input.x_obs[d] - node_proto[best_i][d]);
            }
            normalize_inplace<D_OBS>(node_proto[best_i]);
            for (int o = 0; o < D_OUT; ++o) {
                node_out[best_i][o] += static_cast<float>(lr) * (ws.input.y_obs[o] - node_out[best_i][o]);
            }
            normalize_inplace<D_OUT>(node_out[best_i]);
        }

        // Dynamic morphology growth / prune unless frozen
        if (!ctrl.morphology_frozen) {
            if (best_sim < 0.72f && node_proto.size() < 48 && (tick % 40 == 0)) {
                int idx = static_cast<int>(node_proto.size());
                node_proto.push_back(ws.input.x_obs);
                node_out.push_back(ws.input.has_consequence ? ws.input.y_obs : node_out[best_i]);
                edges.push_back({best_i, idx});
                edge_weights.push_back(0.4f);
                num_splits++;
                mean_local_dim = 2.0 + 0.05 * static_cast<double>(node_proto.size());
                effective_rank = std::min<double>(16.0, 2.0 + 0.2 * static_cast<double>(node_proto.size()));
            } else if (node_proto.size() > 8 && (tick % 250 == 0) && !edges.empty()) {
                edges.pop_back();
                edge_weights.pop_back();
                num_prunes++;
            }
        }

        double wn = 0.0;
        for (float ew : edge_weights) wn += static_cast<double>(ew) * static_cast<double>(ew);
        last_weight_norm = std::sqrt(wn + static_cast<double>(node_proto.size()));
        finite_ok = std::isfinite(last_mean_act) && std::isfinite(last_max_abs_act) && std::isfinite(last_weight_norm);
    }
};

int run_selftests() {
    // 1. RamTelemetryRing bounded capacity (default 4096), Welford stats, explicit drop count, gzip flush
    {
        RamTelemetryRing ring_default;
        assert(ring_default.capacity() == 4096);
        assert(ring_default.dropped_records() == 0);

        RamTelemetryRing ring(4, true);
        for (int i = 1; i <= 7; ++i) {
            TelemetryRecord r;
            r.wall_utc = "2026-12-15T00:00:00Z";
            r.tick = i * 10;
            r.mean_act = static_cast<double>(i);
            r.max_abs_act = static_cast<double>(i) * 1.5;
            r.weight_norm = 2.0;
            r.num_nodes = 4 + i;
            r.num_edges = 3 + i;
            r.effective_rank = 3.0;
            r.primary_metric = 0.8;
            r.anomaly = (i == 6);
            ring.push(r);
        }
        // Pushed 7 into capacity 4 -> 3 explicit drops!
        assert(ring.total_pushed() == 7);
        assert(ring.size() == 4);
        assert(ring.dropped_records() == 3);
        assert(ring.total_anomalies() == 1);
        assert(ring.stats_mean_act().count == 7);
        assert(std::abs(ring.stats_mean_act().min - 1.0) < 1e-9);
        assert(std::abs(ring.stats_mean_act().max - 7.0) < 1e-9);
        assert(std::abs(ring.stats_mean_act().mean - 4.0) < 1e-9);
        assert(std::abs(ring.stats_mean_act().variance() - (28.0 / 6.0)) < 1e-9);

        auto scratch = create_isolated_scratch_dir("");
        auto chunk_p = ring.flush_gzip_chunk(scratch);
        assert(std::filesystem::exists(chunk_p));
        assert(chunk_p.filename().string() == "chunk_000001.jsonl.gz");
        assert(ring.size() == 0);
        assert(ring.total_flushed() == 4);
        assert(ring.dropped_records() == 3);

        // Verify lossless gzip decompression matches pushed trailing 4 records (ticks 40, 50, 60, 70)
        std::string decompressed = gzip_decompress_to_string(read_file_bytes(chunk_p));
        assert(decompressed.find("\"tick\":40") != std::string::npos);
        assert(decompressed.find("\"tick\":70") != std::string::npos);
        assert(decompressed.find("\"tick\":30") == std::string::npos);
        assert(std::filesystem::exists(scratch / "telemetry_summary.json"));
    }

    // 2. Observer neutrality when RamTelemetryRing disabled
    {
        RamTelemetryRing disabled_ring(16, false);
        TelemetryRecord r;
        r.tick = 1;
        disabled_ring.push(r);
        assert(disabled_ring.total_pushed() == 0);
        auto scratch = create_isolated_scratch_dir("");
        auto cp = disabled_ring.flush_gzip_chunk(scratch);
        assert(cp.empty());
        assert(!std::filesystem::exists(scratch / "telemetry_chunks"));
        assert(!std::filesystem::exists(scratch / "telemetry_summary.json"));
    }

    // 3. Scratch isolation refuses non-empty & registered directories
    {
        auto scratch = create_isolated_scratch_dir("");
        atomic_write_string(scratch / "meta.json", "{}");
        bool refused = false;
        try {
            (void)create_isolated_scratch_dir(scratch);
        } catch (const std::runtime_error& e) {
            if (std::string(e.what()).find("SAFETY REFUSAL") != std::string::npos) {
                refused = true;
            }
        }
        assert(refused);
    }

    // 4. SC19V2 dynamic morphology envelope + tamper rejection
    {
        std::vector<uint8_t> core = {1, 2, 3, 4, 5};
        std::vector<uint8_t> morpho = {10, 20, 30, 40, 50, 60};
        Sc19MorphologyMeta meta;
        meta.node_count = 12;
        meta.edge_count = 22;
        auto env = wrap_sc19_envelope(SC19_SUBSTRATE_GENERIC, core, morpho, meta);
        auto u = unwrap_sc19_envelope(env, SC19_SUBSTRATE_GENERIC);
        assert(u.core_payload == core);
        assert(u.morpho_payload == morpho);
        assert(u.header.morpho_node_count == 12);
        assert(u.header.morpho_edge_count == 22);

        // Tamper header field morpho_node_count -> envelope_sha256 must fail!
        auto bad_hdr = env;
        bad_hdr[32] ^= 0x01;
        bool caught = false;
        try {
            (void)unwrap_sc19_envelope(bad_hdr, SC19_SUBSTRATE_GENERIC);
        } catch (const std::runtime_error&) {
            caught = true;
        }
        assert(caught);
    }

    std::cout << "{\"selftest\":\"PASS\",\"ring_cap\":4096,\"gzip_roundtrip\":true,\"scratch_guard\":true,\"sc19v2_envelope\":true}\n";
    return 0;
}

int run_trajectory(const VivariumOptsV2& opt) {
    if (opt.individual_dir.empty()) {
        throw std::runtime_error("--individual-dir is required for mode=" + opt.mode);
    }
    install_signal_handlers();
    std::filesystem::path ind_dir(opt.individual_dir);
    std::filesystem::create_directories(ind_dir);
    IndividualMetaInfo meta = load_individual_meta_info(ind_dir);
    uint64_t ckpt_seq = meta.next_ckpt_seq;
    std::string last_ckpt_id;

    MorphoAgentState st;
    if (!opt.resume_ckpt.empty()) {
        try {
            std::string bin_sha;
            auto unwrapped = load_and_verify_checkpoint_fail_closed_v2(opt.resume_ckpt, SC19_SUBSTRATE_GENERIC, bin_sha);
            st.deserialize(unwrapped);
            std::filesystem::path rp(opt.resume_ckpt);
            std::string fn = rp.filename().string();
            if (fn.size() > 4 && fn.compare(fn.size() - 4, 4, ".bin") == 0) {
                last_ckpt_id = fn.substr(0, fn.size() - 4);
            }
        } catch (const std::exception& e) {
            write_status_json(ind_dir, meta, "faulted", 0, false, "", std::string("resume_failed: ") + e.what());
            throw;
        }
    } else {
        st.init(opt.seed);
    }

    RamTelemetryRing tel_ring(opt.telemetry_ring_cap, !opt.no_telemetry);

    auto t_start = std::chrono::steady_clock::now();
    auto t_last_ckpt = t_start;
    auto t_last_hb = t_start;
    int64_t ticks_executed = 0;
    int64_t start_tick = st.tick;
    bool stop_requested = false;
    bool stop_wants_ckpt = true;
    std::string stop_reason;

    write_status_json(ind_dir, meta, "running", st.tick, st.finite_ok, last_ckpt_id, "");
    if (!opt.no_telemetry) {
        write_capability_manifest_json(ind_dir, meta, "SC19_V2_HARNESS", st.ctrl, st.morpho_meta());
    }

    auto apply_ctrl = [&](const std::string& /*type*/, const JsonVal& /*payload*/, const Sc19ControlState& /*next*/, std::string& /*err*/) -> bool {
        return true;
    };

    auto do_publish_ckpt = [&](bool milestone, const std::string& reason) -> CkptPublishResult {
        double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        auto res = publish_atomic_checkpoint_v2(
            ind_dir, meta, ckpt_seq++, SC19_SUBSTRATE_GENERIC, "SC19_V2_HARNESS",
            st.seed, st.tick, st.exper_events, elapsed, elapsed, st.rng_sha256(),
            milestone, reason, st.serialize_core(), st.serialize_morpho(), st.morpho_meta()
        );
        last_ckpt_id = res.ckpt_id;
        return res;
    };

    auto trigger_ckpt_cmd = [&](bool milestone, const std::string& reason) -> CkptPublishResult {
        return do_publish_ckpt(milestone, reason);
    };

    auto inspect_fn = [&]() -> std::string {
        std::ostringstream os;
        os << "tick=" << st.tick
           << ",nodes=" << st.node_proto.size()
           << ",edges=" << st.edges.size()
           << ",law=" << st.ctrl.active_law
           << ",dropped=" << tel_ring.dropped_records();
        return os.str();
    };

    poll_commands_dir_v2(ind_dir, st.tick, opt.no_ckpt, st.processed_cmd_ids, st.ctrl,
                         stop_requested, stop_wants_ckpt, stop_reason,
                         apply_ctrl, trigger_ckpt_cmd, inspect_fn);

    while (!stop_requested) {
        if (g_sigterm_received) {
            stop_requested = true;
            stop_wants_ckpt = true;
            stop_reason = "sigterm";
            break;
        }
        if (opt.max_ticks > 0 && st.tick >= opt.max_ticks) {
            stop_reason = "max_ticks";
            break;
        }
        if (opt.add_ticks > 0 && ticks_executed >= opt.add_ticks) {
            stop_reason = "add_ticks";
            break;
        }
        if (opt.max_wall_sec > 0.0) {
            double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
            if (el >= opt.max_wall_sec) {
                stop_reason = "max_wall_sec";
                break;
            }
        }

        st.step();
        ticks_executed++;
        if (!st.finite_ok) {
            write_status_json(ind_dir, meta, "faulted", st.tick, false, last_ckpt_id, "non_finite_state");
            return 2;
        }

        if (!opt.no_telemetry && (st.tick % opt.telemetry_interval == 0)) {
            double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
            TelemetryRecord rec;
            rec.wall_utc = format_utc_iso8601();
            rec.active_compute_sec = el;
            rec.wall_elapsed_sec = el;
            rec.tick = st.tick;
            rec.experiential_events = st.exper_events;
            rec.quiet_frac = (st.tick > 0) ? static_cast<double>(st.quiet_ticks) / static_cast<double>(st.tick) : 0.0;
            rec.mean_act = st.last_mean_act;
            rec.max_abs_act = st.last_max_abs_act;
            rec.finite_ok = st.finite_ok;
            rec.weight_norm = st.last_weight_norm;
            rec.mod_mean = st.ctrl.modulation_gain;
            rec.mod_max = st.ctrl.modulation_gain;
            rec.pending_cmds = count_pending_commands(ind_dir);
            rec.last_ckpt_id = last_ckpt_id;
            rec.num_nodes = static_cast<int32_t>(st.node_proto.size());
            rec.num_edges = static_cast<int32_t>(st.edges.size());
            rec.mean_local_dim = st.mean_local_dim;
            rec.effective_rank = st.effective_rank;
            rec.num_splits = st.num_splits;
            rec.num_merges = st.num_merges;
            rec.num_prunes = st.num_prunes;
            rec.active_ops_per_tick = static_cast<double>(st.node_proto.size() * D_OBS);
            rec.state_bytes = st.serialize_core().size() + st.serialize_morpho().size();
            rec.active_law = st.ctrl.active_law;
            rec.law_blend_alpha = st.ctrl.law_blend_alpha;
            rec.tempo_vs_tau = st.ctrl.tempo_vs_tau;
            rec.modulation_gain = st.ctrl.modulation_gain;
            rec.plasticity_frozen = st.ctrl.plasticity_frozen;
            rec.morphology_frozen = st.ctrl.morphology_frozen;
            rec.primary_metric = st.last_primary_metric;
            rec.anomaly = !st.finite_ok || (st.last_max_abs_act > 100.0);
            tel_ring.push(rec);

            if (opt.telemetry_flush_interval > 0 && (tel_ring.size() >= static_cast<size_t>(opt.telemetry_flush_interval))) {
                tel_ring.flush_gzip_chunk(ind_dir);
            }
        }

        if ((ticks_executed % 64) == 0) {
            bool prev_ctrl_change = false;
            std::string prev_cmd = st.ctrl.last_control_cmd_id;
            poll_commands_dir_v2(ind_dir, st.tick, opt.no_ckpt, st.processed_cmd_ids, st.ctrl,
                                 stop_requested, stop_wants_ckpt, stop_reason,
                                 apply_ctrl, trigger_ckpt_cmd, inspect_fn);
            prev_ctrl_change = (st.ctrl.last_control_cmd_id != prev_cmd);
            if (!opt.no_telemetry && prev_ctrl_change) {
                write_capability_manifest_json(ind_dir, meta, "SC19_V2_HARNESS", st.ctrl, st.morpho_meta());
            }
            auto now_tp = std::chrono::steady_clock::now();
            if (std::chrono::duration<double>(now_tp - t_last_hb).count() >= 1.0) {
                write_status_json(ind_dir, meta, "running", st.tick, st.finite_ok, last_ckpt_id, "");
                t_last_hb = now_tp;
            }
        }

        if (!opt.no_ckpt) {
            bool need_ckpt = false;
            if (opt.ckpt_interval_ticks > 0 && (st.tick % opt.ckpt_interval_ticks == 0)) need_ckpt = true;
            if (!need_ckpt && opt.ckpt_interval_sec > 0.0 && (ticks_executed % 256 == 0)) {
                if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t_last_ckpt).count() >= opt.ckpt_interval_sec) {
                    need_ckpt = true;
                }
            }
            if (need_ckpt) {
                if (!opt.no_telemetry) tel_ring.flush_gzip_chunk(ind_dir);
                do_publish_ckpt(false, "periodic");
                t_last_ckpt = std::chrono::steady_clock::now();
            }
        }
    }

    if (stop_reason.empty()) stop_reason = "completed";

    poll_commands_dir_v2(ind_dir, st.tick, opt.no_ckpt, st.processed_cmd_ids, st.ctrl,
                         stop_requested, stop_wants_ckpt, stop_reason,
                         apply_ctrl, trigger_ckpt_cmd, inspect_fn);

    CkptPublishResult final_ckpt;
    if (!opt.no_ckpt && stop_wants_ckpt) {
        final_ckpt = do_publish_ckpt(false, stop_reason);
    }
    if (!opt.no_telemetry) {
        tel_ring.flush_gzip_chunk(ind_dir);
        write_capability_manifest_json(ind_dir, meta, "SC19_V2_HARNESS", st.ctrl, st.morpho_meta());
    }
    write_status_json(ind_dir, meta, "stopped", st.tick, st.finite_ok, last_ckpt_id, stop_reason);

    std::string final_state_sha = (!opt.no_ckpt && stop_wants_ckpt) ? final_ckpt.sha256 : st.envelope_sha256();
    double wall_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();

    std::cout << std::fixed << std::setprecision(6)
              << "{"
              << "\"substrate\":\"SC19_V2_HARNESS\","
              << "\"seed\":" << st.seed << ","
              << "\"start_tick\":" << start_tick << ","
              << "\"end_tick\":" << st.tick << ","
              << "\"ticks_executed\":" << ticks_executed << ","
              << "\"wall_sec\":" << wall_sec << ","
              << "\"finite_ok\":" << (st.finite_ok ? "true" : "false") << ","
              << "\"nodes\":" << st.node_proto.size() << ","
              << "\"edges\":" << st.edges.size() << ","
              << "\"dropped_records\":" << tel_ring.dropped_records() << ","
              << "\"final_state_sha256\":\"" << final_state_sha << "\","
              << "\"ckpt_path\":\"" << json_escape(final_ckpt.bin_path) << "\""
              << "}\n";
    return st.finite_ok ? 0 : 2;
}

} // namespace

int main(int argc, char** argv) {
    try {
        // Support --mode selftest directly
        for (int i = 1; i + 1 < argc; ++i) {
            if (std::string(argv[i]) == "--mode" && std::string(argv[i + 1]) == "selftest") {
                return run_selftests();
            }
        }
        VivariumOptsV2 opt = parse_vivarium_args_v2(argc, argv);
        if (opt.mode == "run") {
            return run_trajectory(opt);
        } else if (opt.mode == "qualify") {
            VivariumOptsV2 qopt = opt;
            if (qopt.max_ticks <= 0 && qopt.add_ticks <= 0 && qopt.max_wall_sec <= 0.0) {
                qopt.max_ticks = 2000;
            }
            if (qopt.individual_dir.empty()) {
                qopt.individual_dir = create_isolated_scratch_dir("").string();
            }
            return run_trajectory(qopt);
        } else if (opt.mode == "verify-parity") {
            return run_verify_parity_v2(argv[0], opt, "SC19_V2_HARNESS");
        } else if (opt.mode == "test-recovery") {
            return run_test_recovery_v2(argv[0], opt, "SC19_V2_HARNESS", SC19_SUBSTRATE_TCAM);
        }
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
