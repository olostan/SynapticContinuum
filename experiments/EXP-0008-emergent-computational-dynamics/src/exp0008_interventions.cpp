#include "common.hpp"
#include "m1_stream.hpp"
#include "seprs_core.hpp"
#include "hpf_ae_v3.hpp"
#include "c3_local.hpp"

#include <cmath>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using namespace exp0008;

// Cloned-checkpoint causal interventions (I0_sham, I_reset_cue, I1..I8) & read-only probes.
// Never mutates primary checkpoints!

static double l2_diff(const std::vector<double>& a, const std::vector<double>& b) {
    size_t n = std::min(a.size(), b.size());
    double s = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double d = a[i] - b[i];
        s += d * d;
    }
    return std::sqrt(s / std::max<size_t>(1, n));
}

static void run_seprs_interventions(const std::string& ckpt_path, const std::string& out_json) {
    auto bytes = read_verified_checkpoint(ckpt_path);
    SeprsEngine base;
    base.deserialize_checkpoint(bytes);

    auto clone_and_run = [&](auto mutator, uint64_t delta_E, double dt_extra) -> SeprsEngine {
        SeprsEngine e;
        e.deserialize_checkpoint(bytes);
        e.status = StatusCode::RUNNING;
        e.cfg.t_horizon = e.t_now + dt_extra;
        mutator(e);
        e.run(e.counters.n_executed + delta_E, monotonic_now_sec() + 30.0);
        return e;
    };

    const uint64_t dE = 50000;
    const double dT = 200.0;

    // Reference continuation & I0_sham (exact identity clone)
    auto ref = clone_and_run([](SeprsEngine&) {}, dE, dT);
    auto i0 = clone_and_run([](SeprsEngine&) {}, dE, dT);
    double i0_sham_diff = l2_diff(ref.a, i0.a) + l2_diff(ref.w, i0.w);

    // I_reset_cue: clear transient fast state (a, f, z, pq) while preserving durable slow weights w & traces r; inject partial cue
    // Matched naive comparator uses IDENTICAL initial topology, t_novel, and FREE_RUNNING cue-only stream (zero M1 suffix confound!)
    auto i_reset = clone_and_run([](SeprsEngine& e) {
        e.pq.init(e.cfg.Q_max);
        e.stream.init(InputMode::FREE_RUNNING, e.root_seed, 0ULL, 0.0, e.cfg.t_novel);
        std::fill(e.a.begin(), e.a.end(), 0.0);
        std::fill(e.f.begin(), e.f.end(), 0.0);
        std::fill(e.z_re.begin(), e.z_re.end(), 0.0);
        std::fill(e.z_im.begin(), e.z_im.end(), 0.0);
        e.A_pool.fill(0.0);
        for (uint32_t nid : e.channel_nodes[0]) {
            SeprsEvent ev;
            ev.t_arr = e.t_now + 0.1;
            ev.kind_rank = 0;
            ev.dst = static_cast<int32_t>(nid);
            ev.src = -1;
            ev.seq_id = e.next_seq_id++;
            ev.gen_depth = 0;
            ev.ext_val = 0.8f;
            e.pq.push(ev);
        }
    }, dE, dT);

    auto i_reset_naive = clone_and_run([dT](SeprsEngine& e) {
        SeprsConfig c = e.cfg;
        c.freeze_plasticity = true;
        c.t_horizon = dT;
        e.init(c, e.root_seed, 0ULL, InputMode::FREE_RUNNING);
        for (uint32_t nid : e.channel_nodes[0]) {
            SeprsEvent ev;
            ev.t_arr = 0.1;
            ev.kind_rank = 0;
            ev.dst = static_cast<int32_t>(nid);
            ev.src = -1;
            ev.seq_id = e.next_seq_id++;
            ev.gen_depth = 0;
            ev.ext_val = 0.8f;
            e.pq.push(ev);
        }
    }, dE, dT);

    // I1_clamp_mod, I2_shuffle_mod, I3_scalar_mod, I5_sever_feedback, I6b_clamp_tau_mod, I7_frozen
    auto i1 = clone_and_run([](SeprsEngine& e) { e.cfg.clamp_mod = true; e.u = e.cfg.u_base; }, dE, dT);
    auto i2 = clone_and_run([](SeprsEngine& e) { e.cfg.shuffle_mod = true; }, dE, dT);
    auto i3 = clone_and_run([](SeprsEngine& e) { e.cfg.scalar_mod = true; }, dE, dT);
    auto i5 = clone_and_run([](SeprsEngine& e) { e.cfg.sever_mod_feedback = true; }, dE, dT);
    auto i6b = clone_and_run([](SeprsEngine& e) { e.cfg.clamp_tau_mod = true; }, dE, dT);
    auto i7 = clone_and_run([](SeprsEngine& e) { e.cfg.freeze_plasticity = true; }, dE, dT);

    // R2 Split I8: I8a_natural_silence (retains in-flight pq, reports initial_pq_size & max_gen_depth_delta)
    // vs I8b_queue_cleared_silence (explicitly clears pq before silence!)
    size_t init_pq_sz = base.pq.size();
    uint32_t init_max_depth = base.max_gen_depth;
    auto i8a_nat = clone_and_run([](SeprsEngine& e) {
        e.stream.init(InputMode::FREE_RUNNING, e.root_seed, 0ULL, 0.0, e.cfg.t_novel);
    }, dE, 50.0);
    auto i8b_clr = clone_and_run([](SeprsEngine& e) {
        e.pq.init(e.cfg.Q_max);
        e.stream.init(InputMode::FREE_RUNNING, e.root_seed, 0ULL, 0.0, e.cfg.t_novel);
    }, dE, 50.0);

    std::ostringstream js;
    js << "{\n"
       << "  \"substrate\": \"seprs\",\n"
       << "  \"checkpoint\": \"" << json_escape(ckpt_path) << "\",\n"
       << "  \"I0_sham_diff\": " << safe_num(i0_sham_diff) << ",\n"
       << "  \"I_reset_cue_vs_naive_a_diff\": " << safe_num(l2_diff(i_reset.a, i_reset_naive.a)) << ",\n"
       << "  \"I1_clamp_mod_a_diff\": " << safe_num(l2_diff(ref.a, i1.a)) << ",\n"
       << "  \"I1_clamp_mod_w_diff\": " << safe_num(l2_diff(ref.w, i1.w)) << ",\n"
       << "  \"I2_shuffle_mod_a_diff\": " << safe_num(l2_diff(ref.a, i2.a)) << ",\n"
       << "  \"I3_scalar_mod_a_diff\": " << safe_num(l2_diff(ref.a, i3.a)) << ",\n"
       << "  \"I5_sever_feedback_a_diff\": " << safe_num(l2_diff(ref.a, i5.a)) << ",\n"
       << "  \"I6b_clamp_tau_mod_a_diff\": " << safe_num(l2_diff(ref.a, i6b.a)) << ",\n"
       << "  \"I7_frozen_plast_a_diff\": " << safe_num(l2_diff(ref.a, i7.a)) << ",\n"
       << "  \"I7_frozen_plast_w_diff\": " << safe_num(l2_diff(ref.w, i7.w)) << ",\n"
       << "  \"I8_initial_pq_size\": " << init_pq_sz << ",\n"
       << "  \"I8a_natural_silence_exec\": " << (i8a_nat.counters.n_executed - base.counters.n_executed) << ",\n"
       << "  \"I8a_max_gen_depth_delta\": " << (i8a_nat.max_gen_depth - init_max_depth) << ",\n"
       << "  \"I8a_natural_vs_freeze_a_diff\": " << safe_num(l2_diff(i8a_nat.a, base.a)) << ",\n"
       << "  \"I8b_queue_cleared_silence_exec\": " << (i8b_clr.counters.n_executed - base.counters.n_executed) << "\n"
       << "}\n";
    std::string s = js.str();
    atomic_write_bytes(out_json, s.data(), s.size());
}

static void run_hpf_interventions(const std::string& ckpt_path, const std::string& out_json) {
    auto bytes = read_verified_checkpoint(ckpt_path);
    HpfEngine base;
    base.deserialize_checkpoint(bytes);

    auto clone_and_run = [&](auto mutator, double dt_extra) -> HpfEngine {
        HpfEngine e;
        e.deserialize_checkpoint(bytes);
        e.status = StatusCode::RUNNING;
        e.cfg.t_horizon = e.t_now + dt_extra;
        mutator(e);
        e.run(UINT64_MAX, monotonic_now_sec() + 30.0);
        return e;
    };

    const double dT = 10.0; // 200 macro-steps
    auto ref = clone_and_run([](HpfEngine&) {}, dT);
    auto i0 = clone_and_run([](HpfEngine&) {}, dT);
    double i0_sham_diff = l2_diff(ref.x, i0.x) + l2_diff(ref.W, i0.W);

    auto i_reset = clone_and_run([](HpfEngine& e) {
        std::fill(e.x.begin(), e.x.end(), 0.0);
        std::fill(e.x_pre.begin(), e.x_pre.end(), 0.0);
        for (uint32_t nid : e.channel_nodes[0]) {
            e.clamp_val[nid] = 0.8;
            e.clamp_until[nid] = e.t_now + 0.5;
        }
    }, dT);

    auto i_reset_naive = clone_and_run([dT](HpfEngine& e) {
        HpfConfig c = e.cfg;
        c.freeze_plasticity = true;
        e.init(c, e.root_seed, e.cond_id, e.stream.mode);
        e.cfg.t_horizon = dT;
        for (uint32_t nid : e.channel_nodes[0]) {
            e.clamp_val[nid] = 0.8;
            e.clamp_until[nid] = 0.5;
        }
    }, dT);

    auto i1 = clone_and_run([](HpfEngine& e) { e.cfg.clamp_mod = true; e.m.fill(0.5); }, dT);
    auto i2 = clone_and_run([](HpfEngine& e) { e.cfg.shuffle_mod = true; }, dT);
    auto i3 = clone_and_run([](HpfEngine& e) { e.cfg.scalar_mod = true; }, dT);
    auto i5 = clone_and_run([](HpfEngine& e) { e.cfg.sever_mod_feedback = true; }, dT);
    auto i6a = clone_and_run([](HpfEngine& e) {
        double ls = 0.0;
        for (double tv : e.tau_0) ls += std::log(tv);
        std::fill(e.tau_0.begin(), e.tau_0.end(), std::exp(ls / double(e.tau_0.size())));
    }, dT);
    auto i6b = clone_and_run([](HpfEngine& e) { e.cfg.clamp_tau_mod = true; }, dT);
    auto i7 = clone_and_run([](HpfEngine& e) { e.cfg.freeze_plasticity = true; }, dT);
    auto i8_endo = clone_and_run([](HpfEngine& e) {
        e.stream.init(InputMode::FREE_RUNNING, e.root_seed, e.cond_id, 0.0);
    }, dT);

    std::ostringstream js;
    js << "{\n"
       << "  \"substrate\": \"hpf\",\n"
       << "  \"checkpoint\": \"" << json_escape(ckpt_path) << "\",\n"
       << "  \"I0_sham_diff\": " << safe_num(i0_sham_diff) << ",\n"
       << "  \"I_reset_cue_vs_naive_x_diff\": " << safe_num(l2_diff(i_reset.x, i_reset_naive.x)) << ",\n"
       << "  \"I1_clamp_mod_x_diff\": " << safe_num(l2_diff(ref.x, i1.x)) << ",\n"
       << "  \"I1_clamp_mod_W_diff\": " << safe_num(l2_diff(ref.W, i1.W)) << ",\n"
       << "  \"I2_shuffle_mod_x_diff\": " << safe_num(l2_diff(ref.x, i2.x)) << ",\n"
       << "  \"I3_scalar_mod_x_diff\": " << safe_num(l2_diff(ref.x, i3.x)) << ",\n"
       << "  \"I5_sever_feedback_x_diff\": " << safe_num(l2_diff(ref.x, i5.x)) << ",\n"
       << "  \"I6a_homogenize_tau_x_diff\": " << safe_num(l2_diff(ref.x, i6a.x)) << ",\n"
       << "  \"I6b_clamp_tau_mod_x_diff\": " << safe_num(l2_diff(ref.x, i6b.x)) << ",\n"
       << "  \"I7_frozen_plast_x_diff\": " << safe_num(l2_diff(ref.x, i7.x)) << ",\n"
       << "  \"I7_frozen_plast_W_diff\": " << safe_num(l2_diff(ref.W, i7.W)) << ",\n"
       << "  \"I8_silence_vs_freeze_x_diff\": " << safe_num(l2_diff(i8_endo.x, base.x)) << "\n"
       << "}\n";
    std::string s = js.str();
    atomic_write_bytes(out_json, s.data(), s.size());
}

static void run_c3_interventions(const std::string& ckpt_path, const std::string& out_json) {
    auto bytes = read_verified_checkpoint(ckpt_path);
    C3Engine base;
    base.deserialize_checkpoint(bytes);

    auto clone_and_run = [&](auto mutator, uint64_t delta_E, double dt_extra) -> C3Engine {
        C3Engine e;
        e.deserialize_checkpoint(bytes);
        e.status = StatusCode::RUNNING;
        e.cfg.t_horizon = e.t_now + dt_extra;
        mutator(e);
        e.run(e.counters.n_executed + delta_E, monotonic_now_sec() + 30.0);
        return e;
    };

    const uint64_t dE = 10000;
    const double dT = 100.0;
    auto ref = clone_and_run([](C3Engine&) {}, dE, dT);
    auto i0 = clone_and_run([](C3Engine&) {}, dE, dT);
    double i0_sham_diff = (ref.state_digest() == i0.state_digest()) ? 0.0 : 1.0;

    auto i1_decoupled = clone_and_run([](C3Engine& e) { e.cfg.decoupled_mod = true; }, dE, dT);
    auto i7_frozen = clone_and_run([](C3Engine& e) { e.cfg.frozen_tape = true; }, dE, dT);
    auto i8_silence = clone_and_run([](C3Engine& e) {
        e.stream.init(InputMode::FREE_RUNNING, e.root_seed, e.cond_id, 0.0);
    }, dE, dT);

    double ref_u = 0, ref_top1 = 0, i1_u = 0, i1_top1 = 0, i7_u = 0, i7_top1 = 0, i8_u = 0, i8_top1 = 0;
    ref.lineage.summarize(ref_u, ref_top1);
    i1_decoupled.lineage.summarize(i1_u, i1_top1);
    i7_frozen.lineage.summarize(i7_u, i7_top1);
    i8_silence.lineage.summarize(i8_u, i8_top1);

    std::ostringstream js;
    js << "{\n"
       << "  \"substrate\": \"c3\",\n"
       << "  \"checkpoint\": \"" << json_escape(ckpt_path) << "\",\n"
       << "  \"I0_sham_diff\": " << safe_num(i0_sham_diff) << ",\n"
       << "  \"ref_harvest_delta\": " << safe_num(ref.sensory_harvest_energy - base.sensory_harvest_energy) << ",\n"
       << "  \"I1_decoupled_mod_harvest_delta\": " << safe_num(i1_decoupled.sensory_harvest_energy - base.sensory_harvest_energy) << ",\n"
       << "  \"I7_frozen_tape_harvest_delta\": " << safe_num(i7_frozen.sensory_harvest_energy - base.sensory_harvest_energy) << ",\n"
       << "  \"ref_lineage_unique\": " << safe_num(ref_u) << ",\n"
       << "  \"I1_lineage_unique\": " << safe_num(i1_u) << ",\n"
       << "  \"I7_lineage_unique\": " << safe_num(i7_u) << ",\n"
       << "  \"I8_silence_exec\": " << (i8_silence.counters.n_executed - base.counters.n_executed) << "\n"
       << "}\n";
    std::string s = js.str();
    atomic_write_bytes(out_json, s.data(), s.size());
}

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "Usage: exp0008_interventions <seprs|hpf|c3> <ckpt_path> <out_json>\n";
        return 2;
    }
    std::string sub = argv[1];
    std::string ckpt = argv[2];
    std::string out = argv[3];
    try {
        if (sub == "seprs") run_seprs_interventions(ckpt, out);
        else if (sub == "hpf") run_hpf_interventions(ckpt, out);
        else if (sub == "c3") run_c3_interventions(ckpt, out);
        else return 3;
    } catch (const std::exception& ex) {
        std::cerr << "Intervention error: " << ex.what() << "\n";
        return 1;
    }
    return 0;
}
