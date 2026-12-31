#pragma once
// Campaign 15 — Continuum-F^2 Host Facade
// Manages GPU memory, 2-phase barrier-separated endogenous execution, strictly read-only
// snapshots & support-gated prospective forecasting, persistent medium-originated inquiry
// readout/response, and fail-closed "CF02" binary checkpointing (persisting mid-cascade queues!).

#include "cf2_math.cuh"
#include "cf2_types.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace cf2 {

void launch_init_field(DeviceFieldSoA f, uint32_t seed);
void launch_sensory_step(DeviceFieldSoA f, MediumConfig cfg, int is_stream);
void launch_endo_phase1(DeviceFieldSoA f, MediumConfig cfg, int active_len);
void launch_endo_phase2(DeviceFieldSoA f, MediumConfig cfg, int active_len);
void launch_passive_physical_time(DeviceFieldSoA f, float dt_sec, float tau_sec);
void launch_apply_inquiry_response(DeviceFieldSoA f, uint64_t req_id, int resp_type,
                                   float resp_val, int source_id);

static inline void ck(cudaError_t err, const char* msg) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "[CF2 CUDA ERROR] %s: %s\n", msg, cudaGetErrorString(err));
        std::exit(2);
    }
}

struct HostSnapshot {
    MediumConfig cfg;
    int K = 0;
    int num_trunks = 0;
    int tr_mismatch_streak = 0;
    std::vector<float> tr_s, tr_L, tr_R, tr_b, tr_center, tr_rho, tr_kappa, tr_err_ema, tr_log_post;
    std::vector<int> tr_members, tr_member_cnt;

    std::vector<int> parent_trunk, twin_idx, comp_a, comp_b, comp_depth, explained_by, eval_tests;
    std::vector<int> anc_count, src_claim_id;
    std::vector<float> s, L, R_mat, b, center, r2_ema, h, omega_dir, gate_w, comp_gain;
    std::vector<float> anc_x, anc_y, kappa, rho, doubt, trace_err, refractory;
    std::vector<float> ep_spatial_r2, ep_s_bimodal, ep_temp_r2, src_claim_sign;
    std::vector<uint8_t> role, grounded, comp_mode, ep_class;
    std::vector<uint64_t> anc_occ;

    std::vector<float> h_live, last_z, source_cred;
    int has_last_z = 0;
    std::vector<InquiryRequest> inq;
    uint64_t next_req_id = 1, next_occ_id = 1;
    double phys_ms = 0.0;

    std::vector<int> q_curr_prefix, in_curr_q;
    int q_curr_len = 0;
    std::vector<uint32_t> rng;

    uint64_t total_obs = 0, total_endo_rounds = 0, total_endo_active_updates = 0;
    uint64_t cap_exhausted = 0, comp_spawns = 0, comp_stage2_spawns = 0;
    uint64_t comp_confirmed = 0, retro_spawns = 0, inq_emitted = 0;
};

class ContinuumF2 {
public:
    MediumConfig cfg;
    DeviceFieldSoA d;
    uint64_t total_obs = 0;
    uint64_t total_endo_rounds = 0;
    uint64_t total_endo_active_updates = 0;

    explicit ContinuumF2(MediumConfig c) : cfg(c) {
        d.K = cfg.K;
        int K = cfg.K;
        ck(cudaMalloc(&d.num_trunks, sizeof(int)), "num_trunks");
        ck(cudaMalloc(&d.tr_s, P_MAX * sizeof(float)), "tr_s");
        ck(cudaMalloc(&d.tr_L, (size_t)P_MAX * D * R * sizeof(float)), "tr_L");
        ck(cudaMalloc(&d.tr_R, (size_t)P_MAX * D * R * sizeof(float)), "tr_R");
        ck(cudaMalloc(&d.tr_b, (size_t)P_MAX * D * sizeof(float)), "tr_b");
        ck(cudaMalloc(&d.tr_center, (size_t)P_MAX * D * sizeof(float)), "tr_center");
        ck(cudaMalloc(&d.tr_rho, P_MAX * sizeof(float)), "tr_rho");
        ck(cudaMalloc(&d.tr_kappa, P_MAX * sizeof(float)), "tr_kappa");
        ck(cudaMalloc(&d.tr_err_ema, P_MAX * sizeof(float)), "tr_err_ema");
        ck(cudaMalloc(&d.tr_log_post, P_MAX * sizeof(float)), "tr_log_post");
        ck(cudaMalloc(&d.tr_mismatch_streak, sizeof(int)), "tr_mismatch_streak");
        ck(cudaMalloc(&d.tr_members, (size_t)P_MAX * MAX_REG_MEMBERS * sizeof(int)), "tr_members");
        ck(cudaMalloc(&d.tr_member_cnt, P_MAX * sizeof(int)), "tr_member_cnt");

        ck(cudaMalloc(&d.parent_trunk, K * sizeof(int)), "parent_trunk");
        ck(cudaMalloc(&d.s, K * sizeof(float)), "s");
        ck(cudaMalloc(&d.L, (size_t)K * D * R * sizeof(float)), "L");
        ck(cudaMalloc(&d.R_mat, (size_t)K * D * R * sizeof(float)), "R_mat");
        ck(cudaMalloc(&d.b, (size_t)K * D * sizeof(float)), "b");
        ck(cudaMalloc(&d.center, (size_t)K * D * sizeof(float)), "center");
        ck(cudaMalloc(&d.r2_ema, K * sizeof(float)), "r2_ema");
        ck(cudaMalloc(&d.h, (size_t)K * D * sizeof(float)), "h");
        ck(cudaMalloc(&d.omega_dir, (size_t)K * D * sizeof(float)), "omega_dir");
        ck(cudaMalloc(&d.gate_w, (size_t)K * D * sizeof(float)), "gate_w");
        ck(cudaMalloc(&d.twin_idx, K * sizeof(int)), "twin_idx");

        ck(cudaMalloc(&d.role, K * sizeof(uint8_t)), "role");
        ck(cudaMalloc(&d.grounded, K * sizeof(uint8_t)), "grounded");
        ck(cudaMalloc(&d.comp_mode, K * sizeof(uint8_t)), "comp_mode");
        ck(cudaMalloc(&d.comp_a, K * sizeof(int)), "comp_a");
        ck(cudaMalloc(&d.comp_b, K * sizeof(int)), "comp_b");
        ck(cudaMalloc(&d.comp_depth, K * sizeof(int)), "comp_depth");
        ck(cudaMalloc(&d.explained_by, K * sizeof(int)), "explained_by");
        ck(cudaMalloc(&d.comp_gain, K * sizeof(float)), "comp_gain");
        ck(cudaMalloc(&d.eval_tests, K * sizeof(int)), "eval_tests");

        ck(cudaMalloc(&d.anc_x, (size_t)K * N_ANC * D * sizeof(float)), "anc_x");
        ck(cudaMalloc(&d.anc_y, (size_t)K * N_ANC * D * sizeof(float)), "anc_y");
        ck(cudaMalloc(&d.anc_occ, (size_t)K * N_ANC * sizeof(uint64_t)), "anc_occ");
        ck(cudaMalloc(&d.anc_count, K * sizeof(int)), "anc_count");

        ck(cudaMalloc(&d.kappa, K * sizeof(float)), "kappa");
        ck(cudaMalloc(&d.rho, K * sizeof(float)), "rho");
        ck(cudaMalloc(&d.doubt, K * sizeof(float)), "doubt");
        ck(cudaMalloc(&d.trace_err, K * sizeof(float)), "trace_err");
        ck(cudaMalloc(&d.refractory, K * sizeof(float)), "refractory");
        ck(cudaMalloc(&d.ep_class, K * sizeof(uint8_t)), "ep_class");
        ck(cudaMalloc(&d.ep_spatial_r2, K * sizeof(float)), "ep_spatial_r2");
        ck(cudaMalloc(&d.ep_s_bimodal, K * sizeof(float)), "ep_s_bimodal");
        ck(cudaMalloc(&d.ep_temp_r2, K * sizeof(float)), "ep_temp_r2");
        ck(cudaMalloc(&d.src_claim_id, K * sizeof(int)), "src_claim_id");
        ck(cudaMalloc(&d.src_claim_sign, K * sizeof(float)), "src_claim_sign");

        ck(cudaMalloc(&d.d_h_live, D * sizeof(float)), "d_h_live");
        ck(cudaMalloc(&d.d_last_z, D * sizeof(float)), "d_last_z");
        ck(cudaMalloc(&d.d_has_last_z, sizeof(int)), "d_has_last_z");
        ck(cudaMalloc(&d.d_source_cred, MAX_SOURCES * sizeof(float)), "d_source_cred");
        ck(cudaMalloc(&d.d_inq, MAX_INQ * sizeof(InquiryRequest)), "d_inq");
        ck(cudaMalloc(&d.d_next_req_id, sizeof(uint64_t)), "d_next_req_id");
        ck(cudaMalloc(&d.d_next_occ_id, sizeof(uint64_t)), "d_next_occ_id");
        ck(cudaMalloc(&d.d_phys_ms, sizeof(double)), "d_phys_ms");

        ck(cudaMalloc(&d.dirty, K * sizeof(uint8_t)), "dirty");
        ck(cudaMalloc(&d.ep_class_next, K * sizeof(uint8_t)), "ep_class_next");
        ck(cudaMalloc(&d.ep_sp_next, K * sizeof(float)), "ep_sp_next");
        ck(cudaMalloc(&d.ep_bi_next, K * sizeof(float)), "ep_bi_next");
        ck(cudaMalloc(&d.ep_tmp_next, K * sizeof(float)), "ep_tmp_next");
        ck(cudaMalloc(&d.doubt_next, K * sizeof(float)), "doubt_next");
        ck(cudaMalloc(&d.eval_tests_next, K * sizeof(int)), "eval_tests_next");
        ck(cudaMalloc(&d.explained_by_next, K * sizeof(int)), "explained_by_next");
        ck(cudaMalloc(&d.twin_next, K * sizeof(int)), "twin_next");
        ck(cudaMalloc(&d.b_next, (size_t)K * D * sizeof(float)), "b_next");
        ck(cudaMalloc(&d.spawn_claimed, K * sizeof(int)), "spawn_claimed");
        ck(cudaMalloc(&d.spawn_kind, K * sizeof(uint8_t)), "spawn_kind");
        ck(cudaMalloc(&d.spawn_comp_mode, K * sizeof(uint8_t)), "spawn_comp_mode");
        ck(cudaMalloc(&d.spawn_a, K * sizeof(int)), "spawn_a");
        ck(cudaMalloc(&d.spawn_b, K * sizeof(int)), "spawn_b");
        ck(cudaMalloc(&d.spawn_parent_chart, K * sizeof(int)), "spawn_parent_chart");
        ck(cudaMalloc(&d.spawn_trunk, K * sizeof(int)), "spawn_trunk");
        ck(cudaMalloc(&d.spawn_depth, K * sizeof(int)), "spawn_depth");
        ck(cudaMalloc(&d.spawn_gain, K * sizeof(float)), "spawn_gain");
        ck(cudaMalloc(&d.stg_inq_valid, K * sizeof(int)), "stg_inq_valid");
        ck(cudaMalloc(&d.stg_inq_origin, K * sizeof(uint8_t)), "stg_inq_origin");
        ck(cudaMalloc(&d.stg_inq_urg, K * sizeof(float)), "stg_inq_urg");
        ck(cudaMalloc(&d.stg_inq_dir, (size_t)K * D * sizeof(float)), "stg_inq_dir");

        ck(cudaMalloc(&d.q_curr, K * sizeof(int)), "q_curr");
        ck(cudaMalloc(&d.q_next, K * sizeof(int)), "q_next");
        ck(cudaMalloc(&d.q_curr_len, sizeof(int)), "q_curr_len");
        ck(cudaMalloc(&d.q_next_len, sizeof(int)), "q_next_len");
        ck(cudaMalloc(&d.in_curr_q, K * sizeof(int)), "in_curr_q");
        ck(cudaMalloc(&d.in_next_q, K * sizeof(int)), "in_next_q");

        ck(cudaMalloc(&d.d_obs_x, D * sizeof(float)), "d_obs_x");
        ck(cudaMalloc(&d.d_obs_y, D * sizeof(float)), "d_obs_y");
        ck(cudaMalloc(&d.d_rng, K * sizeof(uint32_t)), "d_rng");
        ck(cudaMalloc(&d.d_cap_exhausted, sizeof(uint64_t)), "d_cap_exhausted");
        ck(cudaMalloc(&d.d_comp_spawns, sizeof(uint64_t)), "d_comp_spawns");
        ck(cudaMalloc(&d.d_comp_stage2_spawns, sizeof(uint64_t)), "d_comp_stage2_spawns");
        ck(cudaMalloc(&d.d_comp_confirmed, sizeof(uint64_t)), "d_comp_confirmed");
        ck(cudaMalloc(&d.d_retro_spawns, sizeof(uint64_t)), "d_retro_spawns");
        ck(cudaMalloc(&d.d_inq_emitted, sizeof(uint64_t)), "d_inq_emitted");

        ck(cudaMemset(d.q_curr_len, 0, sizeof(int)), "zero q_curr_len");
        ck(cudaMemset(d.q_next_len, 0, sizeof(int)), "zero q_next_len");
        ck(cudaMemset(d.d_cap_exhausted, 0, sizeof(uint64_t)), "zero cap");
        ck(cudaMemset(d.d_comp_spawns, 0, sizeof(uint64_t)), "zero comp");
        ck(cudaMemset(d.d_comp_stage2_spawns, 0, sizeof(uint64_t)), "zero comp2");
        ck(cudaMemset(d.d_comp_confirmed, 0, sizeof(uint64_t)), "zero conf");
        ck(cudaMemset(d.d_retro_spawns, 0, sizeof(uint64_t)), "zero retro");
        ck(cudaMemset(d.d_inq_emitted, 0, sizeof(uint64_t)), "zero inq");

        launch_init_field(d, cfg.seed);
        ck(cudaDeviceSynchronize(), "init sync");
    }

    ~ContinuumF2() {
        cudaFree(d.num_trunks); cudaFree(d.tr_s); cudaFree(d.tr_L); cudaFree(d.tr_R);
        cudaFree(d.tr_b); cudaFree(d.tr_center); cudaFree(d.tr_rho); cudaFree(d.tr_kappa);
        cudaFree(d.tr_err_ema); cudaFree(d.tr_log_post); cudaFree(d.tr_mismatch_streak);
        cudaFree(d.tr_members); cudaFree(d.tr_member_cnt);
        cudaFree(d.parent_trunk); cudaFree(d.s); cudaFree(d.L); cudaFree(d.R_mat);
        cudaFree(d.b); cudaFree(d.center); cudaFree(d.r2_ema); cudaFree(d.h);
        cudaFree(d.omega_dir); cudaFree(d.gate_w); cudaFree(d.twin_idx);
        cudaFree(d.role); cudaFree(d.grounded); cudaFree(d.comp_mode);
        cudaFree(d.comp_a); cudaFree(d.comp_b); cudaFree(d.comp_depth);
        cudaFree(d.explained_by); cudaFree(d.comp_gain); cudaFree(d.eval_tests);
        cudaFree(d.anc_x); cudaFree(d.anc_y); cudaFree(d.anc_occ); cudaFree(d.anc_count);
        cudaFree(d.kappa); cudaFree(d.rho); cudaFree(d.doubt); cudaFree(d.trace_err);
        cudaFree(d.refractory); cudaFree(d.ep_class); cudaFree(d.ep_spatial_r2);
        cudaFree(d.ep_s_bimodal); cudaFree(d.ep_temp_r2); cudaFree(d.src_claim_id);
        cudaFree(d.src_claim_sign);
        cudaFree(d.d_h_live); cudaFree(d.d_last_z); cudaFree(d.d_has_last_z);
        cudaFree(d.d_source_cred); cudaFree(d.d_inq); cudaFree(d.d_next_req_id);
        cudaFree(d.d_next_occ_id); cudaFree(d.d_phys_ms);
        cudaFree(d.dirty); cudaFree(d.ep_class_next); cudaFree(d.ep_sp_next);
        cudaFree(d.ep_bi_next); cudaFree(d.ep_tmp_next); cudaFree(d.doubt_next);
        cudaFree(d.eval_tests_next); cudaFree(d.explained_by_next); cudaFree(d.twin_next);
        cudaFree(d.b_next); cudaFree(d.spawn_claimed); cudaFree(d.spawn_kind);
        cudaFree(d.spawn_comp_mode); cudaFree(d.spawn_a); cudaFree(d.spawn_b);
        cudaFree(d.spawn_parent_chart); cudaFree(d.spawn_trunk); cudaFree(d.spawn_depth);
        cudaFree(d.spawn_gain); cudaFree(d.stg_inq_valid); cudaFree(d.stg_inq_origin);
        cudaFree(d.stg_inq_urg); cudaFree(d.stg_inq_dir);
        cudaFree(d.q_curr); cudaFree(d.q_next); cudaFree(d.q_curr_len); cudaFree(d.q_next_len);
        cudaFree(d.in_curr_q); cudaFree(d.in_next_q);
        cudaFree(d.d_obs_x); cudaFree(d.d_obs_y); cudaFree(d.d_rng);
        cudaFree(d.d_cap_exhausted); cudaFree(d.d_comp_spawns); cudaFree(d.d_comp_stage2_spawns);
        cudaFree(d.d_comp_confirmed); cudaFree(d.d_retro_spawns); cudaFree(d.d_inq_emitted);
    }

    void observe(const float* x, const float* y) {
        ck(cudaMemcpy(d.d_obs_x, x, D * sizeof(float), cudaMemcpyHostToDevice), "h2d x");
        ck(cudaMemcpy(d.d_obs_y, y, D * sizeof(float), cudaMemcpyHostToDevice), "h2d y");
        launch_sensory_step(d, cfg, 0);
        total_obs++;
    }

    void observe_stream(const float* z) {
        ck(cudaMemcpy(d.d_obs_y, z, D * sizeof(float), cudaMemcpyHostToDevice), "h2d z");
        launch_sensory_step(d, cfg, 1);
        total_obs++;
    }

    void mark_stream_break() {
        int zero = 0;
        ck(cudaMemcpy(d.d_has_last_z, &zero, sizeof(int), cudaMemcpyHostToDevice), "break");
    }

    void receive_inquiry_response(uint64_t req_id, InquiryRespType resp_type, float resp_val, int source_id) {
        launch_apply_inquiry_response(d, req_id, (int)resp_type, resp_val, source_id);
    }

    // Strict 2-phase barrier-separated endogenous round. Returns number of active units processed (0 => earned quiet!)
    int step_endogenous() {
        int qlen = 0;
        ck(cudaMemcpy(&qlen, d.q_curr_len, sizeof(int), cudaMemcpyDeviceToHost), "qlen");
        if (qlen <= 0) return 0;
        if (qlen > d.K) qlen = d.K;

        launch_endo_phase1(d, cfg, qlen);
        launch_endo_phase2(d, cfg, qlen);

        std::swap(d.q_curr, d.q_next);
        std::swap(d.in_curr_q, d.in_next_q);
        std::swap(d.q_curr_len, d.q_next_len);
        ck(cudaMemset(d.q_next_len, 0, sizeof(int)), "zero q_next_len");

        total_endo_rounds++;
        total_endo_active_updates += (uint64_t)qlen;
        return qlen;
    }

    void observe_physical_time(float dt_sec) {
        if (dt_sec <= 0.0f) return;
        launch_passive_physical_time(d, dt_sec, cfg.passive_tau_sec);
    }

    HostSnapshot snapshot_ro() const {
        ck(cudaDeviceSynchronize(), "snap sync");
        HostSnapshot h;
        int K = d.K;
        h.cfg = cfg;
        h.K = K;
        auto pull = [](auto& v, const auto* dev, size_t n) {
            v.resize(n);
            if (n > 0) ck(cudaMemcpy(v.data(), dev, n * sizeof(v[0]), cudaMemcpyDeviceToHost), "d2h");
        };
        ck(cudaMemcpy(&h.num_trunks, d.num_trunks, sizeof(int), cudaMemcpyDeviceToHost), "nt");
        ck(cudaMemcpy(&h.tr_mismatch_streak, d.tr_mismatch_streak, sizeof(int), cudaMemcpyDeviceToHost), "ms");
        pull(h.tr_s, d.tr_s, P_MAX);
        pull(h.tr_L, d.tr_L, (size_t)P_MAX * D * R);
        pull(h.tr_R, d.tr_R, (size_t)P_MAX * D * R);
        pull(h.tr_b, d.tr_b, (size_t)P_MAX * D);
        pull(h.tr_center, d.tr_center, (size_t)P_MAX * D);
        pull(h.tr_rho, d.tr_rho, P_MAX);
        pull(h.tr_kappa, d.tr_kappa, P_MAX);
        pull(h.tr_err_ema, d.tr_err_ema, P_MAX);
        pull(h.tr_log_post, d.tr_log_post, P_MAX);
        pull(h.tr_members, d.tr_members, (size_t)P_MAX * MAX_REG_MEMBERS);
        pull(h.tr_member_cnt, d.tr_member_cnt, P_MAX);

        pull(h.parent_trunk, d.parent_trunk, K);
        pull(h.s, d.s, K);
        pull(h.L, d.L, (size_t)K * D * R);
        pull(h.R_mat, d.R_mat, (size_t)K * D * R);
        pull(h.b, d.b, (size_t)K * D);
        pull(h.center, d.center, (size_t)K * D);
        pull(h.r2_ema, d.r2_ema, K);
        pull(h.h, d.h, (size_t)K * D);
        pull(h.omega_dir, d.omega_dir, (size_t)K * D);
        pull(h.gate_w, d.gate_w, (size_t)K * D);
        pull(h.twin_idx, d.twin_idx, K);

        pull(h.role, d.role, K);
        pull(h.grounded, d.grounded, K);
        pull(h.comp_mode, d.comp_mode, K);
        pull(h.comp_a, d.comp_a, K);
        pull(h.comp_b, d.comp_b, K);
        pull(h.comp_depth, d.comp_depth, K);
        pull(h.explained_by, d.explained_by, K);
        pull(h.comp_gain, d.comp_gain, K);
        pull(h.eval_tests, d.eval_tests, K);

        pull(h.anc_x, d.anc_x, (size_t)K * N_ANC * D);
        pull(h.anc_y, d.anc_y, (size_t)K * N_ANC * D);
        pull(h.anc_occ, d.anc_occ, (size_t)K * N_ANC);
        pull(h.anc_count, d.anc_count, K);

        pull(h.kappa, d.kappa, K);
        pull(h.rho, d.rho, K);
        pull(h.doubt, d.doubt, K);
        pull(h.trace_err, d.trace_err, K);
        pull(h.refractory, d.refractory, K);
        pull(h.ep_class, d.ep_class, K);
        pull(h.ep_spatial_r2, d.ep_spatial_r2, K);
        pull(h.ep_s_bimodal, d.ep_s_bimodal, K);
        pull(h.ep_temp_r2, d.ep_temp_r2, K);
        pull(h.src_claim_id, d.src_claim_id, K);
        pull(h.src_claim_sign, d.src_claim_sign, K);

        pull(h.h_live, d.d_h_live, D);
        pull(h.last_z, d.d_last_z, D);
        ck(cudaMemcpy(&h.has_last_z, d.d_has_last_z, sizeof(int), cudaMemcpyDeviceToHost), "hlz");
        pull(h.source_cred, d.d_source_cred, MAX_SOURCES);
        pull(h.inq, d.d_inq, MAX_INQ);
        ck(cudaMemcpy(&h.next_req_id, d.d_next_req_id, sizeof(uint64_t), cudaMemcpyDeviceToHost), "nri");
        ck(cudaMemcpy(&h.next_occ_id, d.d_next_occ_id, sizeof(uint64_t), cudaMemcpyDeviceToHost), "noi");
        ck(cudaMemcpy(&h.phys_ms, d.d_phys_ms, sizeof(double), cudaMemcpyDeviceToHost), "pms");

        ck(cudaMemcpy(&h.q_curr_len, d.q_curr_len, sizeof(int), cudaMemcpyDeviceToHost), "qcl");
        if (h.q_curr_len < 0) h.q_curr_len = 0;
        if (h.q_curr_len > K) h.q_curr_len = K;
        pull(h.q_curr_prefix, d.q_curr, (size_t)h.q_curr_len);
        pull(h.in_curr_q, d.in_curr_q, K);
        pull(h.rng, d.d_rng, K);

        h.total_obs = total_obs;
        h.total_endo_rounds = total_endo_rounds;
        h.total_endo_active_updates = total_endo_active_updates;
        ck(cudaMemcpy(&h.cap_exhausted, d.d_cap_exhausted, sizeof(uint64_t), cudaMemcpyDeviceToHost), "cap");
        ck(cudaMemcpy(&h.comp_spawns, d.d_comp_spawns, sizeof(uint64_t), cudaMemcpyDeviceToHost), "cs");
        ck(cudaMemcpy(&h.comp_stage2_spawns, d.d_comp_stage2_spawns, sizeof(uint64_t), cudaMemcpyDeviceToHost), "cs2");
        ck(cudaMemcpy(&h.comp_confirmed, d.d_comp_confirmed, sizeof(uint64_t), cudaMemcpyDeviceToHost), "cc");
        ck(cudaMemcpy(&h.retro_spawns, d.d_retro_spawns, sizeof(uint64_t), cudaMemcpyDeviceToHost), "rs");
        ck(cudaMemcpy(&h.inq_emitted, d.d_inq_emitted, sizeof(uint64_t), cudaMemcpyDeviceToHost), "ie");
        return h;
    }

    // Strictly read-only target-blind prospective forecast using Support-Gated Exact-Lagrange
    // Compositional Synthesis + Regional Trunk + Compositional Operator explanations!
    static ProspectiveForecast forecast_from_snapshot_ro(const HostSnapshot& h, const float* x) {
        ProspectiveForecast pf;
        for (int i = 0; i < D; ++i) {
            pf.pred_map[i] = pf.pred_mean[i] = pf.pred_primary[i] = pf.pred_secondary[i] = x[i];
        }
        // Choose winning regional trunk via causal streaming posterior
        int best_p = 0;
        if (h.cfg.enable_regional_trunks && h.num_trunks > 0) {
            float max_lp = -1e30f;
            for (int p = 0; p < h.num_trunks; ++p) {
                if (h.tr_log_post[p] > max_lp) { max_lp = h.tr_log_post[p]; best_p = p; }
            }
            pf.trunk_id = best_p;
        }
        // Find nearest grounded empirical chart: prefer in-support charts across ALL trunks
        // (breaking ties on overlapping sensory spaces via causal trunk log-posterior tr_log_post!),
        // falling back to best_p's regional members for out-of-support compositional synthesis.
        int best_k = -1;
        float best_score = 1e30f;
        float best_d2 = 1e30f;
        for (int k = 0; k < h.K; ++k) {
            if (h.role[k] != ROLE_EMPIRICAL) continue;
            float d2 = vdist2(x, h.center.data() + (size_t)k * D);
            int pk = h.parent_trunk[k];
            float lp_pen = (h.cfg.enable_regional_trunks && pk >= 0 && pk < h.num_trunks)
                ? (-0.12f * h.tr_log_post[pk]) : 0.0f;
            float sc = d2 + lp_pen;
            if (sc < best_score) { best_score = sc; best_k = k; best_d2 = d2; }
        }
        if (best_k < 0) return pf;
        int eff_p = (h.cfg.enable_regional_trunks && h.parent_trunk[best_k] >= 0) ? h.parent_trunk[best_k] : best_p;
        pf.trunk_id = eff_p;
        std::vector<int> regional_emp;
        for (int k = 0; k < h.K; ++k) {
            if (h.role[k] != ROLE_EMPIRICAL) continue;
            if (h.cfg.enable_regional_trunks && h.parent_trunk[k] != eff_p) continue;
            regional_emp.push_back(k);
        }
        pf.primary_chart = best_k;
        pf.epistemic_doubt = h.doubt[best_k];
        pf.valid = true;

        // Check support-gated compositional synthesis when x is OUT-OF-SUPPORT of nearest grounded chart!
        bool in_support = (h.rho[best_k] >= 8.0f && best_d2 <= 2.8f * std::max(0.08f, h.r2_ema[best_k]));
        if (!in_support && h.cfg.enable_support_gated_comp && regional_emp.size() >= 3) {
            int M = std::min((int)regional_emp.size(), 24);
            std::vector<float> cflat((size_t)M * D);
            for (int i = 0; i < M; ++i) {
                std::memcpy(cflat.data() + (size_t)i * D,
                            h.center.data() + (size_t)regional_emp[i] * D, D * sizeof(float));
            }
            std::vector<float> w(M, 0.0f);
            solve_exact_affine_host(cflat.data(), M, x, 0.08f, w.data());
            float x_hat[D] = {0}, y_comp[D] = {0};
            for (int i = 0; i < M; ++i) {
                if (std::fabs(w[i]) < 1e-4f) continue;
                int ck_id = regional_emp[i];
                const float* ck = h.center.data() + (size_t)ck_id * D;
                float pk[D];
                eval_chart_leaf(ck_id, h.cfg.enable_regional_trunks, h.parent_trunk.data(),
                                h.tr_s.data(), h.tr_L.data(), h.tr_R.data(),
                                h.s.data(), h.L.data(), h.R_mat.data(), h.b.data(), h.center.data(), ck, pk);
                for (int d_i = 0; d_i < D; ++d_i) {
                    x_hat[d_i] += w[i] * ck[d_i];
                    y_comp[d_i] += w[i] * pk[d_i];
                }
            }
            // Add local residual linear response on (x - x_hat)
            float dx_res[D];
            for (int d_i = 0; d_i < D; ++d_i) dx_res[d_i] = x[d_i] - x_hat[d_i];
            if (h.cfg.enable_regional_trunks && best_p >= 0 && best_p < h.num_trunks) {
                apply_slr_add(h.tr_s[best_p], h.tr_L.data() + (size_t)best_p * D * R,
                              h.tr_R.data() + (size_t)best_p * D * R, dx_res, y_comp);
            }
            for (int d_i = 0; d_i < D; ++d_i) {
                pf.pred_primary[d_i] = pf.pred_secondary[d_i] = pf.pred_map[d_i] = pf.pred_mean[d_i] = y_comp[d_i];
            }
            pf.used_composition = true;
            return pf;
        }

        // In-support prediction: if chart best_k is explained by a discovered ROLE_COMP_OP, use it!
        int eval_k = (h.explained_by[best_k] >= 0) ? h.explained_by[best_k] : best_k;
        eval_unit_op(eval_k, h.cfg.enable_regional_trunks, h.role.data(), h.comp_mode.data(),
                     h.comp_a.data(), h.comp_b.data(), h.parent_trunk.data(),
                     h.tr_s.data(), h.tr_L.data(), h.tr_R.data(),
                     h.s.data(), h.L.data(), h.R_mat.data(), h.b.data(), h.center.data(),
                     x, pf.pred_primary);
        pf.used_composition = (eval_k != best_k);

        int tw = h.twin_idx[best_k];
        if (tw >= 0 && tw < h.K && h.role[tw] == ROLE_FIBER_TWIN) {
            pf.has_twin = true;
            pf.secondary_chart = tw;
            eval_chart_leaf(tw, h.cfg.enable_regional_trunks, h.parent_trunk.data(),
                            h.tr_s.data(), h.tr_L.data(), h.tr_R.data(),
                            h.s.data(), h.L.data(), h.R_mat.data(), h.b.data(), h.center.data(),
                            x, pf.pred_secondary);
            float logit = vdot(h.gate_w.data() + (size_t)best_k * D, h.h_live.data())
                        + 3.0f * h.src_claim_sign[best_k];
            pf.p_primary = 1.0f / (1.0f + std::exp(-clampf(logit, -8.0f, 8.0f)));
            for (int i = 0; i < D; ++i) {
                pf.pred_mean[i] = pf.p_primary * pf.pred_primary[i] + (1.0f - pf.p_primary) * pf.pred_secondary[i];
                pf.pred_map[i] = (pf.p_primary >= 0.5f) ? pf.pred_primary[i] : pf.pred_secondary[i];
            }
        } else {
            for (int i = 0; i < D; ++i) {
                pf.pred_secondary[i] = pf.pred_map[i] = pf.pred_mean[i] = pf.pred_primary[i];
            }
        }
        return pf;
    }

    ProspectiveForecast sealed_prospective_forecast_ro(const float* x) const {
        return forecast_from_snapshot_ro(snapshot_ro(), x);
    }

    // Read-only active persistent inquiries emitted natively by the medium
    std::vector<InquiryRequest> open_inquiries_ro() const {
        HostSnapshot h = snapshot_ro();
        std::vector<InquiryRequest> out;
        for (const auto& rq : h.inq) {
            if (rq.status == REQ_OPEN) out.push_back(rq);
        }
        return out;
    }

    LiveStats stats_ro() const {
        HostSnapshot h = snapshot_ro();
        LiveStats st;
        st.num_trunks = h.num_trunks;
        st.active_queue_len = h.q_curr_len;
        st.elapsed_physical_sec = h.phys_ms * 0.001;
        st.total_obs = h.total_obs;
        st.total_endo_rounds = h.total_endo_rounds;
        st.total_endo_active_updates = h.total_endo_active_updates;
        st.capacity_exhausted = h.cap_exhausted;
        st.comp_spawns = h.comp_spawns;
        st.comp_stage2_spawns = h.comp_stage2_spawns;
        st.comp_confirmed = h.comp_confirmed;
        st.retro_spawns = h.retro_spawns;
        st.inq_emitted = h.inq_emitted;
        double sd = 0.0;
        for (int k = 0; k < h.K; ++k) {
            if (h.role[k] == ROLE_FREE) continue;
            st.active_charts++;
            if (h.role[k] == ROLE_EMPIRICAL) st.empirical_charts++;
            else if (h.role[k] == ROLE_FIBER_TWIN) {
                st.fiber_twins++;
                if (h.grounded[k] == 0) st.retro_hyp_twins++;
            } else if (h.role[k] == ROLE_COMP_OP) {
                st.comp_ops++;
                if (h.comp_depth[k] >= 2) st.comp_ops_depth2plus++;
                if (h.grounded[k] == 1) st.comp_ops_confirmed++;
            }
            sd += h.doubt[k];
            if (h.doubt[k] > st.max_doubt) st.max_doubt = h.doubt[k];
            if (!std::isfinite(h.s[k]) || !std::isfinite(h.doubt[k]) || !std::isfinite(h.b[(size_t)k * D]))
                st.all_finite = false;
        }
        for (const auto& rq : h.inq) {
            if (rq.status == REQ_OPEN) st.open_inquiries++;
            else if (rq.status == REQ_WAITING) st.waiting_inquiries++;
        }
        if (st.active_charts > 0) st.mean_doubt = (float)(sd / st.active_charts);
        return st;
    }

    // Fail-closed "CF02" binary checkpoint save (persists FULL state including mid-cascade queues & inquiries!)
    bool save_checkpoint(const std::string& path) const {
        HostSnapshot h = snapshot_ro();
        std::ofstream f(path, std::ios::binary);
        if (!f) return false;
        auto wr = [&](const auto& v) { f.write((const char*)&v, sizeof(v)); };
        auto wrv = [&](const auto& vec) {
            uint64_t n = vec.size();
            wr(n);
            if (n > 0) f.write((const char*)vec.data(), n * sizeof(vec[0]));
        };
        uint32_t magic = CKPT_MAGIC, ver = CKPT_VERSION, dim = (uint32_t)D;
        wr(magic); wr(ver); wr(dim); wr(h.cfg);
        wr(h.K); wr(h.num_trunks); wr(h.tr_mismatch_streak);
        wrv(h.tr_s); wrv(h.tr_L); wrv(h.tr_R); wrv(h.tr_b); wrv(h.tr_center);
        wrv(h.tr_rho); wrv(h.tr_kappa); wrv(h.tr_err_ema); wrv(h.tr_log_post);
        wrv(h.tr_members); wrv(h.tr_member_cnt);
        wrv(h.parent_trunk); wrv(h.s); wrv(h.L); wrv(h.R_mat); wrv(h.b); wrv(h.center);
        wrv(h.r2_ema); wrv(h.h); wrv(h.omega_dir); wrv(h.gate_w); wrv(h.twin_idx);
        wrv(h.role); wrv(h.grounded); wrv(h.comp_mode); wrv(h.comp_a); wrv(h.comp_b);
        wrv(h.comp_depth); wrv(h.explained_by); wrv(h.comp_gain); wrv(h.eval_tests);
        wrv(h.anc_x); wrv(h.anc_y); wrv(h.anc_occ); wrv(h.anc_count);
        wrv(h.kappa); wrv(h.rho); wrv(h.doubt); wrv(h.trace_err); wrv(h.refractory);
        wrv(h.ep_class); wrv(h.ep_spatial_r2); wrv(h.ep_s_bimodal); wrv(h.ep_temp_r2);
        wrv(h.src_claim_id); wrv(h.src_claim_sign);
        wrv(h.h_live); wrv(h.last_z); wr(h.has_last_z); wrv(h.source_cred);
        wrv(h.inq); wr(h.next_req_id); wr(h.next_occ_id); wr(h.phys_ms);
        wr(h.q_curr_len); wrv(h.q_curr_prefix); wrv(h.in_curr_q); wrv(h.rng);
        wr(h.total_obs); wr(h.total_endo_rounds); wr(h.total_endo_active_updates);
        wr(h.cap_exhausted); wr(h.comp_spawns); wr(h.comp_stage2_spawns);
        wr(h.comp_confirmed); wr(h.retro_spawns); wr(h.inq_emitted);
        return (bool)f;
    }

    // Fail-closed "CF02" binary checkpoint load (verifies magic, version, D, and K!)
    bool load_checkpoint(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        auto rd = [&](auto& v) { f.read((char*)&v, sizeof(v)); return (bool)f; };
        auto rdv = [&](auto& vec) {
            uint64_t n = 0;
            if (!rd(n)) return false;
            vec.resize((size_t)n);
            if (n > 0) f.read((char*)vec.data(), n * sizeof(vec[0]));
            return (bool)f;
        };
        uint32_t magic = 0, ver = 0, dim = 0;
        HostSnapshot h;
        if (!rd(magic) || !rd(ver) || !rd(dim) || !rd(h.cfg)) return false;
        if (magic != CKPT_MAGIC || ver != CKPT_VERSION || dim != (uint32_t)D) return false;
        if (!rd(h.K) || h.K != d.K || !rd(h.num_trunks) || !rd(h.tr_mismatch_streak)) return false;

        if (!rdv(h.tr_s) || !rdv(h.tr_L) || !rdv(h.tr_R) || !rdv(h.tr_b) || !rdv(h.tr_center) ||
            !rdv(h.tr_rho) || !rdv(h.tr_kappa) || !rdv(h.tr_err_ema) || !rdv(h.tr_log_post) ||
            !rdv(h.tr_members) || !rdv(h.tr_member_cnt) ||
            !rdv(h.parent_trunk) || !rdv(h.s) || !rdv(h.L) || !rdv(h.R_mat) || !rdv(h.b) || !rdv(h.center) ||
            !rdv(h.r2_ema) || !rdv(h.h) || !rdv(h.omega_dir) || !rdv(h.gate_w) || !rdv(h.twin_idx) ||
            !rdv(h.role) || !rdv(h.grounded) || !rdv(h.comp_mode) || !rdv(h.comp_a) || !rdv(h.comp_b) ||
            !rdv(h.comp_depth) || !rdv(h.explained_by) || !rdv(h.comp_gain) || !rdv(h.eval_tests) ||
            !rdv(h.anc_x) || !rdv(h.anc_y) || !rdv(h.anc_occ) || !rdv(h.anc_count) ||
            !rdv(h.kappa) || !rdv(h.rho) || !rdv(h.doubt) || !rdv(h.trace_err) || !rdv(h.refractory) ||
            !rdv(h.ep_class) || !rdv(h.ep_spatial_r2) || !rdv(h.ep_s_bimodal) || !rdv(h.ep_temp_r2) ||
            !rdv(h.src_claim_id) || !rdv(h.src_claim_sign) ||
            !rdv(h.h_live) || !rdv(h.last_z) || !rd(h.has_last_z) || !rdv(h.source_cred) ||
            !rdv(h.inq) || !rd(h.next_req_id) || !rd(h.next_occ_id) || !rd(h.phys_ms) ||
            !rd(h.q_curr_len) || !rdv(h.q_curr_prefix) || !rdv(h.in_curr_q) || !rdv(h.rng) ||
            !rd(h.total_obs) || !rd(h.total_endo_rounds) || !rd(h.total_endo_active_updates) ||
            !rd(h.cap_exhausted) || !rd(h.comp_spawns) || !rd(h.comp_stage2_spawns) ||
            !rd(h.comp_confirmed) || !rd(h.retro_spawns) || !rd(h.inq_emitted)) return false;

        cfg = h.cfg;
        auto push = [](auto* dev, const auto& vec) {
            if (!vec.empty()) ck(cudaMemcpy(dev, vec.data(), vec.size() * sizeof(vec[0]), cudaMemcpyHostToDevice), "h2d");
        };
        ck(cudaMemcpy(d.num_trunks, &h.num_trunks, sizeof(int), cudaMemcpyHostToDevice), "nt");
        ck(cudaMemcpy(d.tr_mismatch_streak, &h.tr_mismatch_streak, sizeof(int), cudaMemcpyHostToDevice), "ms");
        push(d.tr_s, h.tr_s); push(d.tr_L, h.tr_L); push(d.tr_R, h.tr_R); push(d.tr_b, h.tr_b);
        push(d.tr_center, h.tr_center); push(d.tr_rho, h.tr_rho); push(d.tr_kappa, h.tr_kappa);
        push(d.tr_err_ema, h.tr_err_ema); push(d.tr_log_post, h.tr_log_post);
        push(d.tr_members, h.tr_members); push(d.tr_member_cnt, h.tr_member_cnt);
        push(d.parent_trunk, h.parent_trunk); push(d.s, h.s); push(d.L, h.L); push(d.R_mat, h.R_mat);
        push(d.b, h.b); push(d.center, h.center); push(d.r2_ema, h.r2_ema); push(d.h, h.h);
        push(d.omega_dir, h.omega_dir); push(d.gate_w, h.gate_w); push(d.twin_idx, h.twin_idx);
        push(d.role, h.role); push(d.grounded, h.grounded); push(d.comp_mode, h.comp_mode);
        push(d.comp_a, h.comp_a); push(d.comp_b, h.comp_b); push(d.comp_depth, h.comp_depth);
        push(d.explained_by, h.explained_by); push(d.comp_gain, h.comp_gain); push(d.eval_tests, h.eval_tests);
        push(d.anc_x, h.anc_x); push(d.anc_y, h.anc_y); push(d.anc_occ, h.anc_occ); push(d.anc_count, h.anc_count);
        push(d.kappa, h.kappa); push(d.rho, h.rho); push(d.doubt, h.doubt); push(d.trace_err, h.trace_err);
        push(d.refractory, h.refractory); push(d.ep_class, h.ep_class); push(d.ep_spatial_r2, h.ep_spatial_r2);
        push(d.ep_s_bimodal, h.ep_s_bimodal); push(d.ep_temp_r2, h.ep_temp_r2);
        push(d.src_claim_id, h.src_claim_id); push(d.src_claim_sign, h.src_claim_sign);
        push(d.d_h_live, h.h_live); push(d.d_last_z, h.last_z);
        ck(cudaMemcpy(d.d_has_last_z, &h.has_last_z, sizeof(int), cudaMemcpyHostToDevice), "hlz");
        push(d.d_source_cred, h.source_cred); push(d.d_inq, h.inq);
        ck(cudaMemcpy(d.d_next_req_id, &h.next_req_id, sizeof(uint64_t), cudaMemcpyHostToDevice), "nri");
        ck(cudaMemcpy(d.d_next_occ_id, &h.next_occ_id, sizeof(uint64_t), cudaMemcpyHostToDevice), "noi");
        ck(cudaMemcpy(d.d_phys_ms, &h.phys_ms, sizeof(double), cudaMemcpyHostToDevice), "pms");
        ck(cudaMemcpy(d.q_curr_len, &h.q_curr_len, sizeof(int), cudaMemcpyHostToDevice), "qcl");
        push(d.q_curr, h.q_curr_prefix); push(d.in_curr_q, h.in_curr_q); push(d.d_rng, h.rng);
        ck(cudaMemset(d.q_next_len, 0, sizeof(int)), "zqn");
        ck(cudaMemset(d.in_next_q, 0, d.K * sizeof(int)), "zin");
        total_obs = h.total_obs; total_endo_rounds = h.total_endo_rounds;
        total_endo_active_updates = h.total_endo_active_updates;
        ck(cudaMemcpy(d.d_cap_exhausted, &h.cap_exhausted, sizeof(uint64_t), cudaMemcpyHostToDevice), "cap");
        ck(cudaMemcpy(d.d_comp_spawns, &h.comp_spawns, sizeof(uint64_t), cudaMemcpyHostToDevice), "cs");
        ck(cudaMemcpy(d.d_comp_stage2_spawns, &h.comp_stage2_spawns, sizeof(uint64_t), cudaMemcpyHostToDevice), "cs2");
        ck(cudaMemcpy(d.d_comp_confirmed, &h.comp_confirmed, sizeof(uint64_t), cudaMemcpyHostToDevice), "cc");
        ck(cudaMemcpy(d.d_retro_spawns, &h.retro_spawns, sizeof(uint64_t), cudaMemcpyHostToDevice), "rs");
        ck(cudaMemcpy(d.d_inq_emitted, &h.inq_emitted, sizeof(uint64_t), cudaMemcpyHostToDevice), "ie");
        ck(cudaDeviceSynchronize(), "load sync");
        return true;
    }
};

} // namespace cf2
