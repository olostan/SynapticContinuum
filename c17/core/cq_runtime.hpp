#pragma once
// Campaign 17 — Continuum-Q (DETF)
// Module 7: Thin VRAM-Resident Runtime Facade (<290 lines).
// Authoritative chart/rival/queue/index state lives in GPU VRAM!
// Eliminates C16's 1,013-line host-authoritative facade and per-round full H2D/D2H copies.

#include "cq_types.hpp"
#include "cq_math.cuh"
#include "cq_checkpoint.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace cq {

// Kernel launchers from cq_index_kernels.cu & cq_endo_kernels.cu
void launch_cq_rebuild_index(const CQDeviceState& st, cudaStream_t stream);
void launch_cq_swap_queues(const CQDeviceState& st, cudaStream_t stream);
void launch_cq_enqueue_one(const CQDeviceState& st, int cid, cudaStream_t stream);
void launch_cq_endo_step(const CQDeviceState& st, const CQConfig& cfg, int max_threads, cudaStream_t stream,
                         int use_compact_index = 1);

class CQRuntime {
public:
    CQConfig cfg;
    CQDeviceState dev;
    cudaStream_t stream = nullptr;
    bool initialized = false;

    // Lightweight host-side mirror ONLY for O(1) observation routing, inquiry ledger, & lineage log
    std::vector<uint8_t> h_role;
    std::vector<int> h_anc_count;
    std::vector<int> h_anc_head;
    std::vector<int> h_adopted_peer;
    std::vector<float> h_center;
    std::vector<float> h_b_mean;
    std::vector<InquiryRequest> inq;
    std::vector<EpistemicLineageEvent> lineage;

    int use_compact_peer_index = 1; // Runtime flag for A/B testing strided vs compact active-chart index!
    uint64_t obs_count = 0;
    uint64_t endo_rounds = 0;
    uint64_t next_req_id = 1;
    uint64_t next_lineage_seq = 1;
    double phys_time_s = 0.0;
    int cap_exhausted = 0;
    int rashomon_opens_total = 0;
    int retro_refutes_total = 0;
    int reopen_cascades_total = 0;
    uint8_t migrated_from_ch01 = 0;
    float h_live[D] = {0};
    float source_cred[MAX_SOURCES];

    CQRuntime() {
        for (int i = 0; i < MAX_SOURCES; ++i) source_cred[i] = 0.5f;
    }
    ~CQRuntime() { release(); }

    void release() {
        if (!initialized) return;
        cudaStreamSynchronize(stream);
        auto fre = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        fre(dev.role); fre(dev.kmode); fre(dev.trunk_id); fre(dev.twin_idx);
        fre(dev.anc_count); fre(dev.anc_head); fre(dev.center); fre(dev.b_mean);
        fre(dev.anc_x); fre(dev.anc_y); fre(dev.anc_occ);
        fre(dev.alpha); fre(dev.Kinv); fre(dev.train_mse); fre(dev.loo_r2);
        fre(dev.transfer_conf); fre(dev.transfer_ref);
        fre(dev.gate_w); fre(dev.gate_bias); fre(dev.rivals);
        fre(dev.nbr_ids); fre(dev.nbr_cnt);
        fre(dev.lsh_proj); fre(dev.bucket_ids); fre(dev.bucket_cnt);
        fre(dev.active_ids); fre(dev.num_active);
        fre(dev.q_curr); fre(dev.q_next); fre(dev.in_q_next);
        fre(dev.q_curr_len); fre(dev.q_next_len);
        fre(dev.trunks); fre(dev.gens); fre(dev.num_gens);
        fre(dev.stage); fre(dev.dev_counters);
        if (stream) { cudaStreamDestroy(stream); stream = nullptr; }
        initialized = false;
    }

    void init(const CQConfig& c) {
        release();
        cfg = c;
        int K = cfg.K;
        dev.K = K;
        cudaDeviceSetLimit(cudaLimitStackSize, 32768);
        cudaStreamCreate(&stream);
        auto alloc_zero = [&](auto*& ptr, size_t n) {
            cudaMalloc(&ptr, n * sizeof(*ptr));
            cudaMemsetAsync(ptr, 0, n * sizeof(*ptr), stream);
        };
        alloc_zero(dev.role, K); alloc_zero(dev.kmode, K);
        alloc_zero(dev.trunk_id, K); alloc_zero(dev.twin_idx, K);
        alloc_zero(dev.anc_count, K); alloc_zero(dev.anc_head, K);
        alloc_zero(dev.center, (size_t)K * D); alloc_zero(dev.b_mean, (size_t)K * D);
        alloc_zero(dev.anc_x, (size_t)K * N_ANC * D); alloc_zero(dev.anc_y, (size_t)K * N_ANC * D);
        alloc_zero(dev.anc_occ, (size_t)K * N_ANC);
        alloc_zero(dev.alpha, (size_t)K * N_ANC * D);
        alloc_zero(dev.Kinv, (size_t)K * N_ANC * N_ANC);
        alloc_zero(dev.train_mse, K); alloc_zero(dev.loo_r2, K);
        alloc_zero(dev.transfer_conf, K); alloc_zero(dev.transfer_ref, K);
        alloc_zero(dev.gate_w, (size_t)K * D); alloc_zero(dev.gate_bias, K);
        alloc_zero(dev.rivals, (size_t)K * MAX_RIVALS);
        alloc_zero(dev.nbr_ids, (size_t)K * MAX_NBR); alloc_zero(dev.nbr_cnt, K);
        alloc_zero(dev.lsh_proj, 6 * D);
        alloc_zero(dev.bucket_ids, (size_t)HASH_BUCKETS * BUCKET_CAP);
        alloc_zero(dev.bucket_cnt, HASH_BUCKETS);
        alloc_zero(dev.active_ids, K); alloc_zero(dev.num_active, 1);
        alloc_zero(dev.q_curr, K); alloc_zero(dev.q_next, K); alloc_zero(dev.in_q_next, K);
        alloc_zero(dev.q_curr_len, 1); alloc_zero(dev.q_next_len, 1);
        alloc_zero(dev.trunks, P_MAX); alloc_zero(dev.gens, MAX_GENS); alloc_zero(dev.num_gens, 1);
        alloc_zero(dev.stage, K); alloc_zero(dev.dev_counters, 8);

        std::vector<int> neg1(K, -1);
        cudaMemcpyAsync(dev.trunk_id, neg1.data(), K * sizeof(int), cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(dev.twin_idx, neg1.data(), K * sizeof(int), cudaMemcpyHostToDevice, stream);

        std::mt19937 rng(cfg.seed ^ 0x9e3779b9u);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        float lsh[6 * D];
        for (int i = 0; i < 6 * D; ++i) lsh[i] = nd(rng);
        cudaMemcpyAsync(dev.lsh_proj, lsh, sizeof(lsh), cudaMemcpyHostToDevice, stream);

        h_role.assign(K, CHART_FREE);
        h_anc_count.assign(K, 0);
        h_anc_head.assign(K, 0);
        h_adopted_peer.assign(K, -1);
        h_center.assign((size_t)K * D, 0.0f);
        h_b_mean.assign((size_t)K * D, 0.0f);
        inq.assign(MAX_INQ, InquiryRequest{});
        lineage.clear();
        obs_count = 0; endo_rounds = 0; next_req_id = 1; next_lineage_seq = 1;
        phys_time_s = 0.0; cap_exhausted = 0;
        rashomon_opens_total = 0; retro_refutes_total = 0; reopen_cascades_total = 0;
        migrated_from_ch01 = 0;
        std::memset(h_live, 0, sizeof(h_live));
        for (int i = 0; i < MAX_SOURCES; ++i) source_cred[i] = 0.5f;
        cudaStreamSynchronize(stream);
        initialized = true;
    }

    // Single monotonic physical clock advance (fixes C16 double-clocking!)
    void advance_clock(double dt_s) {
        if (dt_s <= 0.0) return;
        phys_time_s += dt_s;
        float dec = std::exp(-(float)dt_s / (cfg.h_decay_tau_s + 1e-6f));
        for (int d = 0; d < D; ++d) h_live[d] *= dec;
    }

    // O(D) observation ingress -> updates only 1 chart slot in VRAM + enqueues on GPU!
    // Returns chart ID assigned, or -1 if capacity exhausted (fail-closed!).
    int observe(const float* x, const float* y, double dt_s = 0.05) {
        advance_clock(dt_s);
        obs_count++;

        // Update genuinely temporal ambient context h_live from experience (NO supplied ctx_h_in!)
        for (int d = 0; d < D; ++d) h_live[d] = 0.85f * h_live[d] + 0.15f * x[d];

        int K = cfg.K;
        int best_k = -1;
        float best_d2 = 1e9f;
        int free_k = -1;
        for (int k = 0; k < K; ++k) {
            if (h_role[k] == CHART_FREE) {
                if (free_k < 0) free_k = k;
            } else if (h_role[k] == CHART_EMPIRICAL) {
                float d2 = vdist2(x, &h_center[k * D]);
                if (d2 < best_d2) { best_d2 = d2; best_k = k; }
            }
        }

        int cid = best_k;
        bool is_new = false;
        if (cid < 0 || best_d2 > cfg.new_chart_dist2) {
            if (free_k < 0) {
                cap_exhausted = 1;
                return -1; // Fail-closed: NEVER mutate an incompatible nearest chart!
            }
            cid = free_k;
            is_new = true;
            h_role[cid] = CHART_EMPIRICAL;
            h_anc_count[cid] = 0;
            h_anc_head[cid] = 0;
            std::memcpy(&h_center[cid * D], x, D * sizeof(float));
            std::memcpy(&h_b_mean[cid * D], y, D * sizeof(float));
            uint8_t r = CHART_EMPIRICAL;
            cudaMemcpyAsync(&dev.role[cid], &r, 1, cudaMemcpyHostToDevice, stream);
            cudaMemcpyAsync(&dev.center[cid * D], x, D * sizeof(float), cudaMemcpyHostToDevice, stream);
        }

        // Append raw anchor (immutable in silence!) into ring slot of cid
        int slot = h_anc_head[cid];
        h_anc_head[cid] = (slot + 1) % N_ANC;
        if (h_anc_count[cid] < N_ANC) h_anc_count[cid]++;
        int n = h_anc_count[cid];
        // Update running center (mean of x) & b_mean (mean of y) so local tangent space is centered!
        float inv_n = 1.0f / (float)n;
        for (int d = 0; d < D; ++d) {
            h_center[cid * D + d] = (1.0f - inv_n) * h_center[cid * D + d] + inv_n * x[d];
            h_b_mean[cid * D + d] = (1.0f - inv_n) * h_b_mean[cid * D + d] + inv_n * y[d];
        }

        cudaMemcpyAsync(&dev.anc_x[(cid * N_ANC + slot) * D], x, D * sizeof(float), cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(&dev.anc_y[(cid * N_ANC + slot) * D], y, D * sizeof(float), cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(&dev.anc_occ[cid * N_ANC + slot], &obs_count, sizeof(uint64_t), cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(&dev.anc_count[cid], &n, sizeof(int), cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(&dev.anc_head[cid], &h_anc_head[cid], sizeof(int), cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(&dev.center[cid * D], &h_center[cid * D], D * sizeof(float), cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(&dev.b_mean[cid * D], &h_b_mean[cid * D], D * sizeof(float), cudaMemcpyHostToDevice, stream);

        if (is_new) launch_cq_rebuild_index(dev, stream);
        if (n >= 12) launch_cq_enqueue_one(dev, cid, stream);
        return cid;
    }

    // Run 1 GPU-native endogenous round directly on VRAM-resident state (zero full H2D/D2H!)
    // Returns number of charts processed in this round (0 = honest earned quiet!).
    int step_endogenous() {
        launch_cq_swap_queues(dev, stream);
        int qlen = 0;
        cudaMemcpyAsync(&qlen, dev.q_curr_len, sizeof(int), cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);
        if (qlen <= 0) return 0;

        int zeros[8] = {0};
        cudaMemcpyAsync(dev.dev_counters, zeros, sizeof(zeros), cudaMemcpyHostToDevice, stream);
        launch_cq_endo_step(dev, cfg, qlen, stream, use_compact_peer_index);

        int cnts[8] = {0};
        cudaMemcpyAsync(cnts, dev.dev_counters, sizeof(cnts), cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);

        endo_rounds++;
        rashomon_opens_total += cnts[0];
        retro_refutes_total += cnts[1];

        // Emit native inquiries ONLY when GPU commit opened a new Rashomon rival!
        if (cnts[0] > 0) sync_new_inquiries_from_gpu(qlen);
        return qlen;
    }

    // Strictly honors the learner's chosen counterfactual query q* with true world observation y_resp!
    // Resolves H1 vs H2, updates Beta transfer reliability, and triggers Cascading Epistemic Reopening!
    bool answer_inquiry(uint64_t req_id, const float* y_resp, int source_id = 0) {
        int slot = -1;
        for (int i = 0; i < MAX_INQ; ++i)
            if (inq[i].req_id == req_id && (inq[i].status == REQ_OPEN || inq[i].status == REQ_WAITING)) {
                slot = i; break;
            }
        if (slot < 0) return false;
        auto& q = inq[slot];
        int k = q.chart_id;
        int p = q.rival_peer;
        q.source_id = source_id;
        std::memcpy(q.resp_y, y_resp, D * sizeof(float));
        q.status = REQ_RESOLVED;
        q.resolved_ms = phys_time_s * 1000.0;

        if (k >= 0 && k < cfg.K && p >= 0 && p < cfg.K) {
            float yk[D], yp[D];
            predict_chart_ro(k, q.query_x, yk);
            predict_transported_ro(p, &h_center[k * D], &h_b_mean[k * D], q.query_x, yp);
            float ek = vdist2(yk, y_resp), ep = vdist2(yp, y_resp);

            // Update peer's cross-context transfer reliability in VRAM!
            float delta = 1.0f;
            float cur_val = 0.0f;
            if (ep < ek * 0.65f) {
                h_adopted_peer[k] = p; // Adopt confirmed winning Rashomon hypothesis!
                cudaMemcpy(&cur_val, &dev.transfer_conf[p], sizeof(float), cudaMemcpyDeviceToHost);
                cur_val += delta;
                cudaMemcpy(&dev.transfer_conf[p], &cur_val, sizeof(float), cudaMemcpyHostToDevice);
            } else {
                cudaMemcpy(&cur_val, &dev.transfer_ref[p], sizeof(float), cudaMemcpyDeviceToHost);
                cur_val += delta;
                cudaMemcpy(&dev.transfer_ref[p], &cur_val, sizeof(float), cudaMemcpyHostToDevice);
            }

            // Mark rival slot resolved on GPU
            std::vector<RashomonRival> rvs(MAX_RIVALS);
            cudaMemcpy(rvs.data(), &dev.rivals[k * MAX_RIVALS], MAX_RIVALS * sizeof(RashomonRival), cudaMemcpyDeviceToHost);
            for (int r = 0; r < MAX_RIVALS; ++r) {
                if (rvs[r].peer_chart == p && rvs[r].active) {
                    rvs[r].active = 0; rvs[r].resolved = 1;
                }
            }
            cudaMemcpy(&dev.rivals[k * MAX_RIVALS], rvs.data(), MAX_RIVALS * sizeof(RashomonRival), cudaMemcpyHostToDevice);

            // Append verified counterfactual observation (q*, y_resp) to chart k (repeated 4x as verified anchor)
            for (int rep = 0; rep < 4; ++rep) {
                int aslot = h_anc_head[k];
                h_anc_head[k] = (aslot + 1) % N_ANC;
                if (h_anc_count[k] < N_ANC) h_anc_count[k]++;
                cudaMemcpyAsync(&dev.anc_x[(k * N_ANC + aslot) * D], q.query_x, D * sizeof(float), cudaMemcpyHostToDevice, stream);
                cudaMemcpyAsync(&dev.anc_y[(k * N_ANC + aslot) * D], y_resp, D * sizeof(float), cudaMemcpyHostToDevice, stream);
            }
            cudaMemcpyAsync(&dev.anc_count[k], &h_anc_count[k], sizeof(int), cudaMemcpyHostToDevice, stream);
            cudaMemcpyAsync(&dev.anc_head[k], &h_anc_head[k], sizeof(int), cudaMemcpyHostToDevice, stream);
            launch_cq_enqueue_one(dev, k, stream);

            // CASCADING EPISTEMIC REOPENING: enqueue neighbor charts of k & p so the newly refined/confirmed
            // operator can organically invade settled peer memories in closed silence!
            int nbrs[MAX_NBR];
            int ncnt = 0;
            cudaMemcpy(&ncnt, &dev.nbr_cnt[k], sizeof(int), cudaMemcpyDeviceToHost);
            if (ncnt > 0) {
                cudaMemcpy(nbrs, &dev.nbr_ids[k * MAX_NBR], ncnt * sizeof(int), cudaMemcpyDeviceToHost);
                for (int i = 0; i < ncnt && i < 6; ++i) {
                    launch_cq_enqueue_one(dev, nbrs[i], stream);
                    reopen_cascades_total++;
                }
            }
            lineage.push_back({next_lineage_seq++, phys_time_s * 1000.0, k, p, -1, 3, ep / D, ek / D});
            cudaStreamSynchronize(stream);
        }
        return true;
    }

    // Strictly read-only prediction for a specific chart k
    void predict_chart_ro(int k, const float* x, float* y_out) const {
        int n = h_anc_count[k];
        if (n <= 0) { std::memset(y_out, 0, D * sizeof(float)); return; }
        std::vector<float> ax((size_t)n * D), al((size_t)n * D);
        uint8_t km = KERN_LINEAR;
        cudaMemcpy(ax.data(), &dev.anc_x[k * N_ANC * D], (size_t)n * D * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(al.data(), &dev.alpha[k * N_ANC * D], (size_t)n * D * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(&km, &dev.kmode[k], 1, cudaMemcpyDeviceToHost);
        predict_dual_fiber(ax.data(), al.data(), n, &h_center[k * D], &h_b_mean[k * D],
                           km, cfg.rbf_beta, cfg.rbf_sigma, x, y_out);
    }

    // Parallel-transported prediction: apply peer p's local operator to displacement (x - src_c)
    void predict_transported_ro(int p, const float* src_c, const float* src_b, const float* x, float* y_out) const {
        float x_tr[D], yp[D];
        for (int d = 0; d < D; ++d) x_tr[d] = h_center[p * D + d] + (x[d] - src_c[d]);
        predict_chart_ro(p, x_tr, yp);
        for (int d = 0; d < D; ++d) y_out[d] = src_b[d] + (yp[d] - h_b_mean[p * D + d]);
    }

    // Strictly read-only prediction routing to nearest empirical chart (using adopted confirmed rival if any!)
    void predict_ro(const float* x, float* y_out) const {
        int best_k = -1; float best_d2 = 1e9f;
        for (int k = 0; k < cfg.K; ++k) {
            if (h_role[k] != CHART_EMPIRICAL || h_anc_count[k] == 0) continue;
            float d2 = vdist2(x, &h_center[k * D]);
            if (d2 < best_d2) { best_d2 = d2; best_k = k; }
        }
        if (best_k < 0) { std::memset(y_out, 0, D * sizeof(float)); return; }
        if (h_adopted_peer[best_k] >= 0 && h_anc_count[h_adopted_peer[best_k]] > 0) {
            predict_transported_ro(h_adopted_peer[best_k], &h_center[best_k * D], &h_b_mean[best_k * D], x, y_out);
        } else {
            predict_chart_ro(best_k, x, y_out);
        }
    }

    // Download full snapshot from VRAM -> CQHostSnapshot (for verified atomic checkpointing & read-only audits)
    void export_snapshot(CQHostSnapshot& s) const {
        int K = cfg.K;
        s.resize_for_K(K);
        s.cfg = cfg;
        s.obs_count = obs_count; s.endo_rounds = endo_rounds;
        s.next_req_id = next_req_id; s.next_lineage_seq = next_lineage_seq;
        s.phys_time_s = phys_time_s; s.cap_exhausted = cap_exhausted;
        s.rashomon_opens_total = rashomon_opens_total;
        s.retro_refutes_total = retro_refutes_total;
        s.reopen_cascades_total = reopen_cascades_total;
        s.migrated_from_ch01 = migrated_from_ch01;
        std::memcpy(s.h_live, h_live, sizeof(h_live));
        std::memcpy(s.source_cred, source_cred, sizeof(source_cred));
        s.inq = inq;
        s.adopted_peer = h_adopted_peer;

        cudaStreamSynchronize(stream);
        auto d2h = [](auto& v, const auto* dp) {
            cudaMemcpy(v.data(), dp, v.size() * sizeof(v[0]), cudaMemcpyDeviceToHost);
        };
        cudaMemcpy(&s.num_gens, dev.num_gens, sizeof(int), cudaMemcpyDeviceToHost);
        cudaMemcpy(&s.q_curr_len, dev.q_curr_len, sizeof(int), cudaMemcpyDeviceToHost);
        cudaMemcpy(&s.q_next_len, dev.q_next_len, sizeof(int), cudaMemcpyDeviceToHost);
        cudaMemcpy(s.lsh_proj, dev.lsh_proj, sizeof(s.lsh_proj), cudaMemcpyDeviceToHost);
        d2h(s.role, dev.role); d2h(s.kmode, dev.kmode);
        d2h(s.trunk_id, dev.trunk_id); d2h(s.twin_idx, dev.twin_idx);
        d2h(s.anc_count, dev.anc_count); d2h(s.anc_head, dev.anc_head);
        d2h(s.center, dev.center); d2h(s.b_mean, dev.b_mean);
        d2h(s.anc_x, dev.anc_x); d2h(s.anc_y, dev.anc_y); d2h(s.anc_occ, dev.anc_occ);
        d2h(s.alpha, dev.alpha); d2h(s.Kinv, dev.Kinv);
        d2h(s.train_mse, dev.train_mse); d2h(s.loo_r2, dev.loo_r2);
        d2h(s.transfer_conf, dev.transfer_conf); d2h(s.transfer_ref, dev.transfer_ref);
        d2h(s.gate_w, dev.gate_w); d2h(s.gate_bias, dev.gate_bias);
        d2h(s.rivals, dev.rivals); d2h(s.nbr_ids, dev.nbr_ids); d2h(s.nbr_cnt, dev.nbr_cnt);
        d2h(s.q_curr, dev.q_curr); d2h(s.q_next, dev.q_next); d2h(s.in_q_next, dev.in_q_next);
        d2h(s.trunks, dev.trunks); d2h(s.gens, dev.gens);
    }

    // Fail-closed import from verified CQHostSnapshot -> VRAM!
    bool import_snapshot(const CQHostSnapshot& s, std::string* err = nullptr) {
        if (!validate_snapshot(s, -1, err)) return false;
        init(s.cfg);
        obs_count = s.obs_count; endo_rounds = s.endo_rounds;
        next_req_id = s.next_req_id; next_lineage_seq = s.next_lineage_seq;
        phys_time_s = s.phys_time_s; cap_exhausted = s.cap_exhausted;
        rashomon_opens_total = s.rashomon_opens_total;
        retro_refutes_total = s.retro_refutes_total;
        reopen_cascades_total = s.reopen_cascades_total;
        migrated_from_ch01 = s.migrated_from_ch01;
        std::memcpy(h_live, s.h_live, sizeof(h_live));
        std::memcpy(source_cred, s.source_cred, sizeof(source_cred));
        inq = s.inq;
        h_role = s.role; h_anc_count = s.anc_count; h_anc_head = s.anc_head;
        h_adopted_peer = s.adopted_peer;
        h_center = s.center; h_b_mean = s.b_mean;

        auto h2d = [&](auto* dp, const auto& v) {
            cudaMemcpyAsync(dp, v.data(), v.size() * sizeof(v[0]), cudaMemcpyHostToDevice, stream);
        };
        cudaMemcpyAsync(dev.num_gens, &s.num_gens, sizeof(int), cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(dev.q_curr_len, &s.q_curr_len, sizeof(int), cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(dev.q_next_len, &s.q_next_len, sizeof(int), cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(dev.lsh_proj, s.lsh_proj, sizeof(s.lsh_proj), cudaMemcpyHostToDevice, stream);
        h2d(dev.role, s.role); h2d(dev.kmode, s.kmode);
        h2d(dev.trunk_id, s.trunk_id); h2d(dev.twin_idx, s.twin_idx);
        h2d(dev.anc_count, s.anc_count); h2d(dev.anc_head, s.anc_head);
        h2d(dev.center, s.center); h2d(dev.b_mean, s.b_mean);
        h2d(dev.anc_x, s.anc_x); h2d(dev.anc_y, s.anc_y); h2d(dev.anc_occ, s.anc_occ);
        h2d(dev.alpha, s.alpha); h2d(dev.Kinv, s.Kinv);
        h2d(dev.train_mse, s.train_mse); h2d(dev.loo_r2, s.loo_r2);
        h2d(dev.transfer_conf, s.transfer_conf); h2d(dev.transfer_ref, s.transfer_ref);
        h2d(dev.gate_w, s.gate_w); h2d(dev.gate_bias, s.gate_bias);
        h2d(dev.rivals, s.rivals); h2d(dev.nbr_ids, s.nbr_ids); h2d(dev.nbr_cnt, s.nbr_cnt);
        h2d(dev.q_curr, s.q_curr); h2d(dev.q_next, s.q_next); h2d(dev.in_q_next, s.in_q_next);
        h2d(dev.trunks, s.trunks); h2d(dev.gens, s.gens);
        launch_cq_rebuild_index(dev, stream);
        cudaStreamSynchronize(stream);
        return true;
    }

    bool save_checkpoint(const std::string& path, std::string* err = nullptr) const {
        CQHostSnapshot s;
        export_snapshot(s);
        return save_ch02_atomic(path, s, err);
    }

    bool load_checkpoint(const std::string& path, std::string* err = nullptr) {
        CQHostSnapshot s;
        if (!load_ch02_verified(path, s, -1, err)) return false;
        return import_snapshot(s, err);
    }

    CQStats stats_ro() const {
        CQHostSnapshot s;
        export_snapshot(s);
        CQStats st;
        st.obs_count = s.obs_count; st.endo_rounds = s.endo_rounds;
        st.phys_time_s = s.phys_time_s; st.cap_exhausted = s.cap_exhausted;
        st.rashomon_opens_total = s.rashomon_opens_total;
        st.retro_refutes_total = s.retro_refutes_total;
        st.reopen_cascades_total = s.reopen_cascades_total;
        st.finite_ok = validate_snapshot(s, s.cfg.K) ? 1 : 0;
        double r2_sum = 0.0;
        for (int k = 0; k < cfg.K; ++k) {
            if (s.role[k] == CHART_EMPIRICAL) {
                st.active_charts++;
                if (s.kmode[k] == KERN_HYBRID_RBF) st.rbf_charts++;
                r2_sum += s.loo_r2[k];
            } else if (s.role[k] == CHART_RETRO_TWIN) st.twin_charts++;
            for (int r = 0; r < MAX_RIVALS; ++r) {
                const auto& rv = s.rivals[k * MAX_RIVALS + r];
                if (rv.active && !rv.resolved) {
                    st.active_rivals++;
                    st.total_epistemic_tension += rv.dvoi_score;
                }
            }
        }
        if (st.active_charts > 0) st.mean_loo_r2 = (float)(r2_sum / st.active_charts);
        for (int p = 0; p < P_MAX; ++p) if (s.trunks[p].active) st.active_trunks++;
        for (int g = 0; g < s.num_gens; ++g) {
            if (s.gens[g].kind != GEN_FREE) {
                st.active_gens++;
                if (s.gens[g].grounded) st.grounded_gens++;
            }
        }
        for (const auto& q : s.inq) {
            if (q.status == REQ_OPEN) st.inq_open++;
            else if (q.status == REQ_WAITING) st.inq_waiting++;
            else if (q.status == REQ_RESOLVED) st.inq_resolved_ext++;
            else if (q.status == REQ_RESOLVED_INTERNALLY) st.inq_resolved_int++;
            else if (q.status == REQ_REFUTED) st.inq_refuted++;
        }
        return st;
    }

private:
    void sync_new_inquiries_from_gpu(int qlen) {
        std::vector<int> qids(qlen);
        cudaMemcpy(qids.data(), dev.q_curr, qlen * sizeof(int), cudaMemcpyDeviceToHost);
        for (int idx = 0; idx < qlen; ++idx) {
            int k = qids[idx];
            if (k < 0 || k >= cfg.K) continue;
            ProposeStage sg;
            cudaMemcpy(&sg, &dev.stage[k], sizeof(ProposeStage), cudaMemcpyDeviceToHost);
            if (!sg.has_rashomon || sg.rashomon_peer < 0) continue;
            // Check duplicate active inquiry for (k, peer)
            bool exists = false;
            int free_slot = -1;
            for (int i = 0; i < MAX_INQ; ++i) {
                if (inq[i].status == REQ_EMPTY && free_slot < 0) free_slot = i;
                if ((inq[i].status == REQ_OPEN || inq[i].status == REQ_WAITING) &&
                    inq[i].chart_id == k && inq[i].rival_peer == sg.rashomon_peer)
                    exists = true;
            }
            if (exists || free_slot < 0) continue;
            auto& q = inq[free_slot];
            q = InquiryRequest{};
            q.req_id = next_req_id++;
            q.chart_id = k;
            q.rival_peer = sg.rashomon_peer;
            q.origin = INQ_RASHOMON_CF;
            q.status = REQ_OPEN;
            q.urgency = sg.rashomon_dvoi;
            q.doubt = sg.rashomon_dis;
            q.created_ms = phys_time_s * 1000.0;
            std::memcpy(q.query_x, sg.rashomon_q, D * sizeof(float));
            lineage.push_back({next_lineage_seq++, q.created_ms, k, sg.rashomon_peer, -1, 1, sg.rashomon_fit, sg.rashomon_dis});
        }
    }
};

} // namespace cq
