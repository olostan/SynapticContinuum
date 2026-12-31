#pragma once
// Campaign 16 — Continuum-H Runtime (Contextual Sparse Generator Field + Dual Woodbury Fibers)
// GPU-native 2-phase barrier-separated endogenous execution, localized O(M * MAX_NBR) graph,
// hardened atomic "CH01" checkpointing, strictly read-only observatory, and fail-closed capacity.

#include "ch_checkpoint.hpp"
#include "ch_math.cuh"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace ch {

#define CH_CUDA_CHECK(call)                                                               \
    do {                                                                                  \
        cudaError_t err__ = (call);                                                       \
        if (err__ != cudaSuccess) {                                                       \
            fprintf(stderr, "CH CUDA error %s:%d: %s\n", __FILE__, __LINE__,              \
                    cudaGetErrorString(err__));                                           \
            std::exit(2);                                                                 \
        }                                                                                 \
    } while (0)

// GPU kernel launchers declared in ch_gpu_kernels.cu
void launch_update_neighbors(int K, const DeviceFieldSoA& d);
void launch_endo_propose(int K, int q_len, const DeviceFieldSoA& d, int n_gens, const MediumConfig& cfg);

class ContinuumH {
public:
    MediumConfig cfg;
    int gpu_id = 0;
    int K = 0;

    // Authoritative host mirror synchronized cleanly with device SoA
    // (Kept compact and explicit for 100% deterministic commit, read-only observatory & bit-exact CH01!)
    int num_trunks = 1;
    int tr_mismatch_streak = 0;
    std::vector<RegionalTrunk> trunks; // [P_MAX]

    std::vector<uint8_t> role;
    std::vector<uint8_t> grounded;
    std::vector<uint8_t> ep_class;
    std::vector<int> parent_trunk;
    std::vector<int> twin_idx;
    std::vector<int> explained_by_gen;
    std::vector<int> eval_tests;
    std::vector<int> last_gen_ver;
    std::vector<int> anc_count;
    std::vector<int> twin_revisions;
    std::vector<float> rho;
    std::vector<float> r2_ema;
    std::vector<float> doubt;
    std::vector<float> refractory;
    std::vector<float> raw_sbi;
    std::vector<float> modg_sbi;
    std::vector<float> modg_spr2;
    std::vector<float> src_claim_sign;
    std::vector<int> src_claim_id;

    std::vector<float> center;     // [K * D]
    std::vector<float> b_mean;     // [K * D]
    std::vector<float> anc_x;      // [K * N_ANC * D]
    std::vector<float> anc_y;      // [K * N_ANC * D]
    std::vector<uint64_t> anc_occ; // [K * N_ANC]
    std::vector<float> alpha;      // [K * N_ANC * D]
    std::vector<float> gate_w;     // [K * D]
    std::vector<int> dual_dirty;   // [K]

    std::vector<int> nbr;          // [K * MAX_NBR]
    std::vector<int> nbr_cnt;      // [K]

    int num_gens = 0;
    int gen_version = 0;
    std::vector<Generator> gens;   // [MAX_GENS]

    std::vector<InquiryRequest> inq; // [MAX_INQ]
    std::vector<float> source_cred;  // [MAX_SOURCES]
    float h_live[D] = {0};
    float last_z[D] = {0};
    int has_last_z = 0;
    uint64_t next_req_id = 1;
    uint64_t next_occ_id = 1;
    double phys_ms = 0.0;

    // Lossless deduplicated event queue
    std::vector<int> q_curr;
    std::vector<int> q_next;
    std::vector<uint8_t> in_curr_q;
    std::vector<uint8_t> in_next_q;

    // Explicit telemetry counters
    uint64_t total_obs = 0;
    uint64_t total_endo_rounds = 0;
    uint64_t total_endo_active_units = 0;
    uint64_t capacity_exhausted = 0;
    uint64_t buried_exposed = 0;
    uint64_t curv_exposed = 0;
    uint64_t twin_revisions_total = 0;
    uint64_t exc_promoted = 0;
    uint64_t inq_emitted = 0;
    bool gpu_ready = false;
    DeviceFieldSoA dev{};

    ContinuumH() = default;
    ~ContinuumH() { release_gpu(); }
    ContinuumH(const ContinuumH&) = delete;
    ContinuumH& operator=(const ContinuumH&) = delete;

    void init(const MediumConfig& c, int device_id = 0) {
        release_gpu();
        cfg = c;
        gpu_id = device_id;
        K = cfg.K;

        trunks.assign(P_MAX, RegionalTrunk{});
        trunks[0].active = 1;
        num_trunks = 1;
        tr_mismatch_streak = 0;

        role.assign(K, CHART_FREE);
        grounded.assign(K, 0);
        ep_class.assign(K, EP_UNKNOWN);
        parent_trunk.assign(K, 0);
        twin_idx.assign(K, -1);
        explained_by_gen.assign(K, -1);
        eval_tests.assign(K, 0);
        last_gen_ver.assign(K, -1);
        anc_count.assign(K, 0);
        twin_revisions.assign(K, 0);
        rho.assign(K, 0.0f);
        r2_ema.assign(K, 0.15f);
        doubt.assign(K, 0.0f);
        refractory.assign(K, 0.0f);
        raw_sbi.assign(K, 0.0f);
        modg_sbi.assign(K, 0.0f);
        modg_spr2.assign(K, -1.0f);
        src_claim_sign.assign(K, 0.0f);
        src_claim_id.assign(K, -1);

        center.assign((size_t)K * D, 0.0f);
        b_mean.assign((size_t)K * D, 0.0f);
        anc_x.assign((size_t)K * N_ANC * D, 0.0f);
        anc_y.assign((size_t)K * N_ANC * D, 0.0f);
        anc_occ.assign((size_t)K * N_ANC, 0ULL);
        alpha.assign((size_t)K * N_ANC * D, 0.0f);
        gate_w.assign((size_t)K * D, 0.0f);
        dual_dirty.assign(K, 0);

        nbr.assign((size_t)K * MAX_NBR, -1);
        nbr_cnt.assign(K, 0);

        gens.assign(MAX_GENS, Generator{});
        num_gens = 0;
        gen_version = 0;

        inq.assign(MAX_INQ, InquiryRequest{});
        source_cred.assign(MAX_SOURCES, 0.5f);
        std::memset(h_live, 0, sizeof(h_live));
        std::memset(last_z, 0, sizeof(last_z));
        has_last_z = 0;
        next_req_id = 1;
        next_occ_id = 1;
        phys_ms = 0.0;

        q_curr.clear(); q_next.clear();
        in_curr_q.assign(K, 0);
        in_next_q.assign(K, 0);

        total_obs = 0; total_endo_rounds = 0; total_endo_active_units = 0;
        capacity_exhausted = 0; buried_exposed = 0; curv_exposed = 0;
        twin_revisions_total = 0; exc_promoted = 0; inq_emitted = 0;

        alloc_gpu();
    }

    void alloc_gpu() {
        CH_CUDA_CHECK(cudaSetDevice(gpu_id));
        dev.K = K;
        CH_CUDA_CHECK(cudaMalloc(&dev.d_trunks, sizeof(RegionalTrunk) * P_MAX));
        CH_CUDA_CHECK(cudaMalloc(&dev.role, sizeof(uint8_t) * K));
        CH_CUDA_CHECK(cudaMalloc(&dev.anc_count, sizeof(int) * K));
        CH_CUDA_CHECK(cudaMalloc(&dev.parent_trunk, sizeof(int) * K));
        CH_CUDA_CHECK(cudaMalloc(&dev.twin_idx, sizeof(int) * K));
        CH_CUDA_CHECK(cudaMalloc(&dev.explained_by_gen, sizeof(int) * K));
        CH_CUDA_CHECK(cudaMalloc(&dev.eval_tests, sizeof(int) * K));
        CH_CUDA_CHECK(cudaMalloc(&dev.center, sizeof(float) * (size_t)K * D));
        CH_CUDA_CHECK(cudaMalloc(&dev.anc_x, sizeof(float) * (size_t)K * N_ANC * D));
        CH_CUDA_CHECK(cudaMalloc(&dev.anc_y, sizeof(float) * (size_t)K * N_ANC * D));
        CH_CUDA_CHECK(cudaMalloc(&dev.alpha, sizeof(float) * (size_t)K * N_ANC * D));
        CH_CUDA_CHECK(cudaMalloc(&dev.nbr, sizeof(int) * (size_t)K * MAX_NBR));
        CH_CUDA_CHECK(cudaMalloc(&dev.nbr_cnt, sizeof(int) * K));
        CH_CUDA_CHECK(cudaMalloc(&dev.d_gens, sizeof(Generator) * MAX_GENS));
        CH_CUDA_CHECK(cudaMalloc(&dev.q_curr, sizeof(int) * K));
        CH_CUDA_CHECK(cudaMalloc(&dev.stg_valid, sizeof(uint8_t) * K));
        CH_CUDA_CHECK(cudaMalloc(&dev.stg_action, sizeof(uint8_t) * K));
        CH_CUDA_CHECK(cudaMalloc(&dev.stg_ep_class, sizeof(uint8_t) * K));
        CH_CUDA_CHECK(cudaMalloc(&dev.stg_sbi, sizeof(float) * K));
        CH_CUDA_CHECK(cudaMalloc(&dev.stg_spr2, sizeof(float) * K));
        CH_CUDA_CHECK(cudaMalloc(&dev.stg_shift, sizeof(float) * K));
        CH_CUDA_CHECK(cudaMalloc(&dev.stg_gain, sizeof(float) * K));
        CH_CUDA_CHECK(cudaMalloc(&dev.stg_src_a, sizeof(int) * K));
        CH_CUDA_CHECK(cudaMalloc(&dev.stg_src_b, sizeof(int) * K));
        CH_CUDA_CHECK(cudaMalloc(&dev.stg_depth, sizeof(int) * K));
        CH_CUDA_CHECK(cudaMalloc(&dev.stg_tests_delta, sizeof(int) * K));
        CH_CUDA_CHECK(cudaMalloc(&dev.stg_axis, sizeof(float) * (size_t)K * D));
        gpu_ready = true;
    }

    void release_gpu() {
        if (!gpu_ready) return;
        cudaSetDevice(gpu_id);
        cudaFree(dev.d_trunks); cudaFree(dev.role); cudaFree(dev.anc_count);
        cudaFree(dev.parent_trunk); cudaFree(dev.twin_idx); cudaFree(dev.explained_by_gen);
        cudaFree(dev.eval_tests); cudaFree(dev.center); cudaFree(dev.anc_x);
        cudaFree(dev.anc_y); cudaFree(dev.alpha); cudaFree(dev.nbr); cudaFree(dev.nbr_cnt);
        cudaFree(dev.d_gens); cudaFree(dev.q_curr);
        cudaFree(dev.stg_valid); cudaFree(dev.stg_action); cudaFree(dev.stg_ep_class);
        cudaFree(dev.stg_sbi); cudaFree(dev.stg_spr2); cudaFree(dev.stg_shift);
        cudaFree(dev.stg_gain); cudaFree(dev.stg_src_a); cudaFree(dev.stg_src_b);
        cudaFree(dev.stg_depth); cudaFree(dev.stg_tests_delta); cudaFree(dev.stg_axis);
        dev = DeviceFieldSoA{};
        gpu_ready = false;
    }

    void enqueue_curr(int k) {
        if (k < 0 || k >= K || in_curr_q[k]) return;
        in_curr_q[k] = 1;
        q_curr.push_back(k);
    }

    void enqueue_next(int k) {
        if (k < 0 || k >= K || in_next_q[k]) return;
        in_next_q[k] = 1;
        q_next.push_back(k);
    }

    int find_free_chart() {
        for (int k = 0; k < K; ++k) if (role[k] == CHART_FREE) return k;
        capacity_exhausted++;
        return -1; // Fail-closed: NEVER silently overwrite live referenced charts!
    }

    int best_trunk_ro() const {
        if (!cfg.enable_trunks) return 0;
        int bp = 0;
        for (int p = 1; p < num_trunks; ++p)
            if (trunks[p].active && trunks[p].log_post > trunks[bp].log_post) bp = p;
        return bp;
    }

    void ensure_dual_solved(int k) {
        if (k < 0 || k >= K || !dual_dirty[k]) return;
        const RegionalTrunk* tr = (cfg.enable_trunks && parent_trunk[k] >= 0) ? &trunks[parent_trunk[k]] : nullptr;
        solve_dual_woodbury_host(center.data() + (size_t)k * D,
                                 anc_x.data() + (size_t)k * N_ANC * D,
                                 anc_y.data() + (size_t)k * N_ANC * D,
                                 anc_count[k], cfg.dual_lambda, tr,
                                 alpha.data() + (size_t)k * N_ANC * D);
        dual_dirty[k] = 0;
    }

    // Strictly READ-ONLY prospective forecast BEFORE seeing y_t (0-byte mutation!)
    ProspectiveForecast sealed_forecast_ro(const float* x, const float* ctx_h_override = nullptr) const {
        ProspectiveForecast pf;
        int bp = best_trunk_ro();
        pf.trunk_id = bp;
        const float* h_use = ctx_h_override ? ctx_h_override : h_live;

        // 1. Support-weighted chart routing (prevents low-count pre-mitosis fragment shadowing!)
        int best_c = -1;
        float best_sc = 1e30f;
        float best_d2 = 1e30f;
        for (int k = 0; k < K; ++k) {
            if (role[k] != CHART_EMPIRICAL) continue;
            float d2 = vdist2(x, center.data() + (size_t)k * D);
            float sup_bonus = 0.012f * std::min(rho[k], 32.0f) + (explained_by_gen[k] >= 0 ? 0.15f : 0.0f);
            float tr_pen = (cfg.enable_trunks && parent_trunk[k] != bp) ? 0.12f : 0.0f;
            float sc = d2 - sup_bonus + tr_pen;
            if (sc < best_sc) { best_sc = sc; best_d2 = d2; best_c = k; }
        }

        // 2. Check zero-shot GEN_DIFF transport if x is out-of-support of all empirical charts
        if (best_c < 0 || best_d2 > cfg.new_chart_dist2) {
            int best_base = -1, best_g = -1;
            float best_td2 = best_d2;
            for (int k = 0; k < K; ++k) {
                if (role[k] != CHART_EMPIRICAL || rho[k] < 6.0f) continue;
                for (int g = 0; g < num_gens; ++g) {
                    if (gens[g].kind != GEN_DIFF) continue;
                    float tc[D];
                    for (int d = 0; d < D; ++d) tc[d] = center[(size_t)k * D + d] + gens[g].dc[d];
                    float td2 = vdist2(x, tc);
                    if (td2 < best_td2 * 0.65f) {
                        best_td2 = td2; best_base = k; best_g = g;
                    }
                }
            }
            if (best_base >= 0 && best_g >= 0) {
                pf.valid = true;
                pf.chart_id = best_base;
                pf.gen_id = best_g;
                pf.used_gen_transport = true;
                for (int d = 0; d < D; ++d) {
                    float v = x[d] + b_mean[(size_t)best_base * D + d] + gens[best_g].db[d] * gens[best_g].db_norm;
                    pf.pred_map[d] = v;
                    pf.pred_mean[d] = v;
                }
                return pf;
            }
        }

        if (best_c < 0) {
            eval_trunk_prior(cfg.enable_trunks ? &trunks[bp] : nullptr, x, pf.pred_map);
            std::memcpy(pf.pred_mean, pf.pred_map, sizeof(float) * D);
            pf.valid = true;
            return pf;
        }

        pf.valid = true;
        pf.chart_id = best_c;
        pf.doubt = doubt[best_c];
        const RegionalTrunk* trk = (cfg.enable_trunks && parent_trunk[best_c] >= 0) ? &trunks[parent_trunk[best_c]] : nullptr;

        // 3. Evaluate primary prediction: GEN_SEQ dual composition or local Dual Woodbury fiber
        int eg = explained_by_gen[best_c];
        if (eg >= 0 && eg < num_gens && gens[eg].kind == GEN_SEQ) {
            int a = gens[eg].src_a, b = gens[eg].src_b;
            const RegionalTrunk* tra = (cfg.enable_trunks && parent_trunk[a] >= 0) ? &trunks[parent_trunk[a]] : nullptr;
            const RegionalTrunk* trb = (cfg.enable_trunks && parent_trunk[b] >= 0) ? &trunks[parent_trunk[b]] : nullptr;
            float mid[D];
            eval_dual_fiber(center.data() + (size_t)a * D, center.data() + (size_t)best_c * D,
                            anc_x.data() + (size_t)a * N_ANC * D, alpha.data() + (size_t)a * N_ANC * D,
                            anc_count[a], tra, x, mid);
            eval_dual_fiber(center.data() + (size_t)b * D, center.data() + (size_t)best_c * D,
                            anc_x.data() + (size_t)b * N_ANC * D, alpha.data() + (size_t)b * N_ANC * D,
                            anc_count[b], trb, mid, pf.pred_map);
            pf.gen_id = eg;
            pf.used_gen_seq = true;
        } else {
            eval_dual_fiber(center.data() + (size_t)best_c * D, center.data() + (size_t)best_c * D,
                            anc_x.data() + (size_t)best_c * N_ANC * D, alpha.data() + (size_t)best_c * N_ANC * D,
                            anc_count[best_c], trk, x, pf.pred_map);
        }

        // 4. Competing retrospective twin + Learned Contextual Gate + Provisional Inquiry Claim
        int tw = twin_idx[best_c];
        if (tw >= 0 && tw < K && role[tw] == CHART_RETRO_TWIN) {
            pf.has_twin = true;
            pf.twin_id = tw;
            float y_prim[D], y_twin[D];
            for (int d = 0; d < D; ++d) {
                float delta = b_mean[(size_t)tw * D + d]; // Twin stores +/- shift vector along exception axis!
                y_prim[d] = pf.pred_map[d] + delta;
                y_twin[d] = pf.pred_map[d] - delta;
            }
            float logit = 0.0f;
            if (cfg.enable_ctx_gate) logit += vdot(gate_w.data() + (size_t)best_c * D, h_use);
            if (src_claim_id[best_c] >= 0) {
                float cred = source_cred[src_claim_id[best_c] % MAX_SOURCES];
                logit += 3.5f * (2.0f * cred - 1.0f) * src_claim_sign[best_c];
            }
            float p = sigmoidf_safe(logit);
            pf.p_primary = p;
            for (int d = 0; d < D; ++d) {
                pf.pred_mean[d] = p * y_prim[d] + (1.0f - p) * y_twin[d];
                pf.pred_map[d] = (p >= 0.5f) ? y_prim[d] : y_twin[d];
            }
        } else {
            std::memcpy(pf.pred_mean, pf.pred_map, sizeof(float) * D);
        }
        return pf;
    }

    // Sensory ingestion (strictly causal: updates trunk posterior, covariant mitosis, local chart,
    // contextual gate, I50 prospective confirmation/refutation, and enqueues affected chart!)
    void observe(const float* x, const float* y, const float* ctx_h_in = nullptr) {
        total_obs++;
        // Update live context trace h_live
        if (ctx_h_in) {
            for (int d = 0; d < D; ++d) h_live[d] = ctx_h_in[d];
        } else if (has_last_z) {
            for (int d = 0; d < D; ++d) h_live[d] = 0.65f * h_live[d] + 0.35f * (x[d] - last_z[d]);
        }

        // 1. Causal Bayesian streaming posterior over regional trunks + Covariant Mitosis
        int bp = best_trunk_ro();
        if (cfg.enable_trunks) {
            float yp[D];
            float max_lp = -1e30f;
            float bp_err = 0.0f;
            for (int p = 0; p < num_trunks; ++p) {
                if (!trunks[p].active) continue;
                eval_trunk_prior(&trunks[p], x, yp);
                float e2 = vdist2(y, yp);
                if (p == bp) bp_err = e2;
                trunks[p].log_post = 0.88f * trunks[p].log_post - 2.2f * e2;
                if (trunks[p].log_post > max_lp) max_lp = trunks[p].log_post;
            }
            for (int p = 0; p < num_trunks; ++p) if (trunks[p].active) trunks[p].log_post -= max_lp;
            bp = best_trunk_ro();

            if (num_trunks < P_MAX && trunks[bp].kappa > 0.85f && bp_err > cfg.trunk_mitosis_ratio * trunks[bp].err_ema) {
                tr_mismatch_streak++;
                if (tr_mismatch_streak >= cfg.trunk_mitosis_streak) {
                    trunks[num_trunks] = trunks[bp];
                    trunks[num_trunks].active = 1;
                    trunks[num_trunks].rho = 0.0f;
                    trunks[num_trunks].kappa = 0.0f;
                    trunks[num_trunks].err_ema = bp_err;
                    trunks[num_trunks].log_post = 0.5f;
                    bp = num_trunks++;
                    tr_mismatch_streak = 0;
                }
            } else {
                tr_mismatch_streak = std::max(0, tr_mismatch_streak - 1);
                trunks[bp].err_ema = 0.94f * trunks[bp].err_ema + 0.06f * bp_err;
            }

            // Update active regional trunk online
            eval_trunk_prior(&trunks[bp], x, yp);
            float eff = cfg.lr_trunk * (1.0f - trunks[bp].kappa);
            float step = eff / (vnorm2(x) + 1.0f);
            for (int i = 0; i < D; ++i) {
                float err = y[i] - yp[i];
                trunks[bp].b[i] += step * err;
                float* Wi = trunks[bp].W + i * D;
                for (int j = 0; j < D; ++j) Wi[j] += step * err * x[j];
            }
            trunks[bp].rho += 1.0f;
            if (trunks[bp].rho > (float)cfg.trunk_mature_n)
                trunks[bp].kappa = std::min(0.97f, trunks[bp].kappa + 0.03f);
        }

        // 2. Route to nearest empirical chart or spawn new chart (fail-closed if full!)
        int best_c = -1;
        float best_d2 = 1e30f;
        for (int k = 0; k < K; ++k) {
            if (role[k] != CHART_EMPIRICAL) continue;
            float d2 = vdist2(x, center.data() + (size_t)k * D);
            if (d2 < best_d2) { best_d2 = d2; best_c = k; }
        }
        bool spawned = false;
        if (best_c < 0 || best_d2 > cfg.new_chart_dist2) {
            int nc = find_free_chart();
            if (nc < 0) {
                // Fail-closed: NEVER fall back to mutating an incompatible established chart when capacity is exhausted!
                std::memcpy(last_z, y, sizeof(float) * D);
                has_last_z = 1;
                return;
            }
            best_c = nc;
            role[nc] = CHART_EMPIRICAL;
            grounded[nc] = 1;
            parent_trunk[nc] = bp;
            std::memcpy(center.data() + (size_t)nc * D, x, sizeof(float) * D);
            spawned = true;
        }

        // 3. Fresh prospective I50 confirmation/refutation for ungrounded GEN_SEQ & answered Inquiries!
        int eg = explained_by_gen[best_c];
        if (eg >= 0 && eg < num_gens && gens[eg].kind == GEN_SEQ && !gens[eg].grounded) {
            ProspectiveForecast pf = sealed_forecast_ro(x);
            float e_gen = vdist2(pf.pred_map, y);
            float e_pers = vdist2(x, y);
            if (e_gen < 0.70f * e_pers) {
                gens[eg].confirm_count++;
                if (gens[eg].confirm_count >= 3) gens[eg].grounded = 1;
            } else {
                gens[eg].refute_count++;
                if (gens[eg].refute_count >= 5) explained_by_gen[best_c] = -1; // Honest epistemic self-correction!
            }
        }

        // 4. Contextual Gate Learning + Inquiry Resolution/Refutation + Exception-Axis Promotion (G^(1)->G^(2))!
        int tw = twin_idx[best_c];
        if (tw >= 0 && tw < K && role[tw] == CHART_RETRO_TWIN) {
            const float* shift_v = b_mean.data() + (size_t)tw * D;
            float disp[D];
            for (int d = 0; d < D; ++d) disp[d] = (y[d] - x[d]) - b_mean[(size_t)best_c * D + d];
            float proj = vdot(disp, shift_v);
            float target = (proj >= 0.0f) ? 1.0f : 0.0f;

            // Update learned contextual gate w_gate with L2 regularization
            if (cfg.enable_ctx_gate) {
                float* gw = gate_w.data() + (size_t)best_c * D;
                float p = sigmoidf_safe(vdot(gw, h_live));
                float err = target - p;
                for (int d = 0; d < D; ++d)
                    gw[d] += cfg.gate_lr * (err * h_live[d] - cfg.gate_l2 * gw[d]);
            }

            // Resolve/refute any REQ_ANSWERED inquiry on best_c & update source credibility!
            for (int q = 0; q < MAX_INQ; ++q) {
                if (inq[q].status == REQ_ANSWERED && inq[q].chart_id == best_c) {
                    bool agreed = ((proj >= 0.0f && inq[q].resp_val >= 0.0f) ||
                                   (proj < 0.0f && inq[q].resp_val < 0.0f));
                    int sid = inq[q].source_id;
                    if (sid >= 0 && sid < MAX_SOURCES) {
                        source_cred[sid] = clampf(source_cred[sid] + (agreed ? 0.08f : -0.14f), 0.05f, 0.98f);
                    }
                    inq[q].status = agreed ? REQ_RESOLVED : REQ_REFUTED;
                    inq[q].resolved_ms = phys_ms;
                    src_claim_sign[best_c] = 0.0f;
                    src_claim_id[best_c] = -1;
                    // ORGANIC EXCEPTION-AXIS PROMOTION (G^(1) -> G^(2)):
                    // Once a buried exception axis is prospectively confirmed, promote it into G!
                    if (agreed && cfg.enable_exc_promotion && num_gens < MAX_GENS) {
                        promote_exception_axis(inq[q].query_dir, best_c);
                    }
                }
            }
        }

        // 5. Append immutable raw episodic anchor & update running stats
        int slot = anc_count[best_c] % N_ANC;
        std::memcpy(anc_x.data() + ((size_t)best_c * N_ANC + slot) * D, x, sizeof(float) * D);
        std::memcpy(anc_y.data() + ((size_t)best_c * N_ANC + slot) * D, y, sizeof(float) * D);
        anc_occ[(size_t)best_c * N_ANC + slot] = next_occ_id++;
        anc_count[best_c]++;
        rho[best_c] += 1.0f;

        float lr_c = 1.0f / std::min(rho[best_c], 48.0f);
        for (int d = 0; d < D; ++d) {
            center[(size_t)best_c * D + d] += lr_c * (x[d] - center[(size_t)best_c * D + d]);
            b_mean[(size_t)best_c * D + d] += lr_c * ((y[d] - x[d]) - b_mean[(size_t)best_c * D + d]);
        }
        r2_ema[best_c] = 0.90f * r2_ema[best_c] + 0.10f * vdist2(x, center.data() + (size_t)best_c * D);
        dual_dirty[best_c] = 1;
        ensure_dual_solved(best_c);

        enqueue_curr(best_c);
        if (spawned) {
            // Wake immediate neighbors when a new empirical chart appears
            for (int m = 0; m < nbr_cnt[best_c]; ++m) enqueue_curr(nbr[(size_t)best_c * MAX_NBR + m]);
        }

        std::memcpy(last_z, y, sizeof(float) * D);
        has_last_z = 1;
    }

    // Passive monotonic physical time (NO manufactured wakeups or dummy stimuli!)
    void observe_physical_time(double dt_sec) {
        if (dt_sec <= 0.0) return;
        phys_ms += dt_sec * 1000.0;
        float dec = expf((float)(-dt_sec / std::max(1.0, (double)cfg.passive_tau_sec)));
        for (int k = 0; k < K; ++k) {
            if (role[k] != CHART_EMPIRICAL) continue;
            src_claim_sign[k] *= dec;
            refractory[k] *= dec;
        }
    }

    // External inquiry service delivery (truthful, unavailable, or fallible!)
    bool deliver_inquiry_response(uint64_t req_id, RespType rtype, int source_id, float val) {
        for (int q = 0; q < MAX_INQ; ++q) {
            if (inq[q].req_id == req_id && (inq[q].status == REQ_OPEN || inq[q].status == REQ_WAITING)) {
                inq[q].last_asked_ms = phys_ms;
                if (rtype == RESP_UNAVAILABLE) {
                    inq[q].status = REQ_WAITING;
                    return true;
                }
                inq[q].status = REQ_ANSWERED;
                inq[q].source_id = source_id;
                inq[q].resp_val = val;
                int c = inq[q].chart_id;
                if (c >= 0 && c < K) {
                    src_claim_sign[c] = (val >= 0.0f) ? 1.0f : -1.0f;
                    src_claim_id[c] = source_id;
                }
                return true;
            }
        }
        return false;
    }

    // Execute ONE barrier-separated GPU-native endogenous round!
    // Returns number of active units processed (0 == genuine 0 Hz earned quiet!).
    int step_endogenous() {
        if (q_curr.empty()) return 0;
        total_endo_rounds++;
        int q_len = (int)q_curr.size();
        total_endo_active_units += (uint64_t)q_len;

        // Ensure all queued charts have up-to-date Dual Woodbury coefficients
        for (int k : q_curr) ensure_dual_solved(k);

        // 1. Sync compact SoA to GPU & update localized O(M * MAX_NBR) neighbor graph on GPU
        sync_h2d_for_endo();
        launch_update_neighbors(K, dev);
        CH_CUDA_CHECK(cudaDeviceSynchronize());
        CH_CUDA_CHECK(cudaMemcpy(nbr.data(), dev.nbr, sizeof(int) * (size_t)K * MAX_NBR, cudaMemcpyDeviceToHost));
        CH_CUDA_CHECK(cudaMemcpy(nbr_cnt.data(), dev.nbr_cnt, sizeof(int) * K, cudaMemcpyDeviceToHost));

        // 2. Localized O(M * MAX_NBR) Invariant Difference-Generator Extraction (GEN_DIFF)
        bool g_grew = false;
        if (cfg.enable_diff_gen) {
            g_grew |= extract_localized_diff_generators();
        }
        if (g_grew) {
            CH_CUDA_CHECK(cudaMemcpy(dev.d_gens, gens.data(), sizeof(Generator) * MAX_GENS, cudaMemcpyHostToDevice));
        }

        // 3. GPU Phase-1 Barrier-Separated Proposal Kernel (Debiased-OMP + Curvature + Dual GEN_SEQ)
        CH_CUDA_CHECK(cudaMemcpy(dev.q_curr, q_curr.data(), sizeof(int) * q_len, cudaMemcpyHostToDevice));
        launch_endo_propose(K, q_len, dev, num_gens, cfg);
        CH_CUDA_CHECK(cudaDeviceSynchronize());

        // 4. Phase-2 Barrier-Separated Commit
        std::vector<uint8_t> h_valid(K), h_action(K), h_ep(K);
        std::vector<float> h_sbi(K), h_spr2(K), h_shift(K), h_gain(K), h_axis((size_t)K * D);
        std::vector<int> h_sa(K), h_sb(K), h_depth(K), h_tdelta(K);

        CH_CUDA_CHECK(cudaMemcpy(h_valid.data(), dev.stg_valid, sizeof(uint8_t) * K, cudaMemcpyDeviceToHost));
        CH_CUDA_CHECK(cudaMemcpy(h_action.data(), dev.stg_action, sizeof(uint8_t) * K, cudaMemcpyDeviceToHost));
        CH_CUDA_CHECK(cudaMemcpy(h_ep.data(), dev.stg_ep_class, sizeof(uint8_t) * K, cudaMemcpyDeviceToHost));
        CH_CUDA_CHECK(cudaMemcpy(h_sbi.data(), dev.stg_sbi, sizeof(float) * K, cudaMemcpyDeviceToHost));
        CH_CUDA_CHECK(cudaMemcpy(h_spr2.data(), dev.stg_spr2, sizeof(float) * K, cudaMemcpyDeviceToHost));
        CH_CUDA_CHECK(cudaMemcpy(h_shift.data(), dev.stg_shift, sizeof(float) * K, cudaMemcpyDeviceToHost));
        CH_CUDA_CHECK(cudaMemcpy(h_gain.data(), dev.stg_gain, sizeof(float) * K, cudaMemcpyDeviceToHost));
        CH_CUDA_CHECK(cudaMemcpy(h_sa.data(), dev.stg_src_a, sizeof(int) * K, cudaMemcpyDeviceToHost));
        CH_CUDA_CHECK(cudaMemcpy(h_sb.data(), dev.stg_src_b, sizeof(int) * K, cudaMemcpyDeviceToHost));
        CH_CUDA_CHECK(cudaMemcpy(h_depth.data(), dev.stg_depth, sizeof(int) * K, cudaMemcpyDeviceToHost));
        CH_CUDA_CHECK(cudaMemcpy(h_tdelta.data(), dev.stg_tests_delta, sizeof(int) * K, cudaMemcpyDeviceToHost));
        CH_CUDA_CHECK(cudaMemcpy(h_axis.data(), dev.stg_axis, sizeof(float) * (size_t)K * D, cudaMemcpyDeviceToHost));

        for (int k : q_curr) {
            eval_tests[k] += h_tdelta[k];
            if (anc_count[k] >= 12) {
                ep_class[k] = h_ep[k];
                modg_sbi[k] = h_sbi[k];
                modg_spr2[k] = h_spr2[k];
            }
            last_gen_ver[k] = gen_version;

            if (!h_valid[k]) continue;

            if (h_action[k] == 1) {
                // Spawn retrospective twin OR revise existing twin if new axis differs significantly!
                const float* ax_u = h_axis.data() + (size_t)k * D;
                float sh = h_shift[k];
                int tw = twin_idx[k];
                if (tw < 0) {
                    int ntw = find_free_chart();
                    if (ntw >= 0) {
                        role[ntw] = CHART_RETRO_TWIN;
                        grounded[ntw] = 0;
                        parent_trunk[ntw] = parent_trunk[k];
                        std::memcpy(center.data() + (size_t)ntw * D, center.data() + (size_t)k * D, sizeof(float) * D);
                        for (int d = 0; d < D; ++d) b_mean[(size_t)ntw * D + d] = sh * ax_u[d];
                        twin_idx[k] = ntw;
                        doubt[k] = clampf(0.4f + 0.05f * h_sbi[k], 0.4f, 0.98f);
                        buried_exposed++;
                        emit_inquiry(k, ntw, INQ_BURIED_EXCEPTION, doubt[k], ax_u);
                    }
                } else {
                    // Check if newly exposed exception axis differs from existing twin axis (revision!)
                    float old_u[D];
                    float onrm = sqrtf(vnorm2(b_mean.data() + (size_t)tw * D) + 1e-12f);
                    for (int d = 0; d < D; ++d) old_u[d] = b_mean[(size_t)tw * D + d] / onrm;
                    if (fabsf(vdot(old_u, ax_u)) < 0.70f && twin_revisions[k] < 3) {
                        for (int d = 0; d < D; ++d) b_mean[(size_t)tw * D + d] = sh * ax_u[d];
                        twin_revisions[k]++;
                        twin_revisions_total++;
                        doubt[k] = clampf(0.5f + 0.05f * h_sbi[k], 0.5f, 0.98f);
                        emit_inquiry(k, tw, INQ_BURIED_EXCEPTION, doubt[k], ax_u);
                    }
                }
            } else if (h_action[k] == 2) {
                // Commit newly discovered non-commutative GEN_SEQ (strictly quarantined grounded=0!)
                if (num_gens < MAX_GENS) {
                    int g = num_gens++;
                    gens[g] = Generator{};
                    gens[g].kind = GEN_SEQ;
                    gens[g].grounded = 0;
                    gens[g].src_a = h_sa[k];
                    gens[g].src_b = h_sb[k];
                    gens[g].depth = h_depth[k];
                    gens[g].gain = h_gain[k];
                    gens[g].created_ms = phys_ms;
                    explained_by_gen[k] = g;
                    gen_version++;
                    if (cfg.enable_gen_reuse) {
                        for (int m = 0; m < nbr_cnt[k]; ++m) enqueue_next(nbr[(size_t)k * MAX_NBR + m]);
                    }
                } else {
                    capacity_exhausted++;
                }
            } else if (h_action[k] == 3) {
                // Curvature-triggered inquiry modulo G!
                curv_exposed++;
                doubt[k] = clampf(0.45f + 0.4f * h_spr2[k], 0.45f, 0.95f);
                emit_inquiry(k, -1, INQ_CURVATURE, doubt[k], h_axis.data() + (size_t)k * D);
            }
        }

        // If G grew this round, wake empirical charts that haven't seen this gen_version yet!
        if (g_grew) {
            for (int k = 0; k < K; ++k) {
                if (role[k] == CHART_EMPIRICAL && anc_count[k] >= 12 && last_gen_ver[k] < gen_version) {
                    enqueue_next(k);
                }
            }
        }

        // Swap lossless deduplicated double-buffered queues
        for (int k : q_curr) in_curr_q[k] = 0;
        q_curr.clear();
        q_curr.swap(q_next);
        in_curr_q.swap(in_next_q);
        return q_len;
    }

    // Strictly READ-ONLY telemetry summary (0-byte mutation!)
    LiveStats stats_ro() const {
        LiveStats st;
        st.num_trunks = num_trunks;
        st.active_queue_len = (int)q_curr.size();
        st.phys_sec = phys_ms / 1000.0;
        st.total_obs = total_obs;
        st.total_endo_rounds = total_endo_rounds;
        st.total_endo_active_units = total_endo_active_units;
        st.capacity_exhausted = capacity_exhausted;
        st.buried_exposed = buried_exposed;
        st.curv_exposed = curv_exposed;
        st.twin_revisions = twin_revisions_total;
        st.exc_promoted = exc_promoted;
        st.inq_emitted = inq_emitted;
        st.src0_cred = source_cred[0];
        st.src1_cred = source_cred[1];

        double dsum = 0.0;
        for (int k = 0; k < K; ++k) {
            if (role[k] == CHART_FREE) continue;
            st.active_charts++;
            if (role[k] == CHART_EMPIRICAL) {
                st.empirical_charts++;
                dsum += doubt[k];
            } else if (role[k] == CHART_RETRO_TWIN) {
                st.retro_twins++;
            }
            for (int d = 0; d < D; ++d) {
                if (!std::isfinite(center[(size_t)k * D + d]) || !std::isfinite(b_mean[(size_t)k * D + d]) ||
                    !std::isfinite(gate_w[(size_t)k * D + d]))
                    st.all_finite = false;
            }
            int na = std::min(anc_count[k], N_ANC);
            for (int s = 0; s < na; ++s) {
                for (int d = 0; d < D; ++d) {
                    if (!std::isfinite(alpha[((size_t)k * N_ANC + s) * D + d])) {
                        st.all_finite = false; break;
                    }
                }
            }
        }
        for (int p = 0; p < num_trunks && p < P_MAX; ++p) {
            if (!trunks[p].active) continue;
            for (int d = 0; d < D; ++d) if (!std::isfinite(trunks[p].b[d])) st.all_finite = false;
            for (int i = 0; i < D * D; ++i) if (!std::isfinite(trunks[p].W[i])) { st.all_finite = false; break; }
        }
        if (st.empirical_charts > 0) st.mean_doubt = (float)(dsum / st.empirical_charts);

        st.total_gens = num_gens;
        for (int g = 0; g < num_gens; ++g) {
            for (int d = 0; d < D; ++d)
                if (!std::isfinite(gens[g].dc[d]) || !std::isfinite(gens[g].db[d])) st.all_finite = false;
            if (gens[g].kind == GEN_DIFF) st.diff_gens++;
            else if (gens[g].kind == GEN_SEQ) st.seq_gens++;
            else if (gens[g].kind == GEN_EXC) st.exc_gens++;
            if (gens[g].depth >= 2) st.depth2plus_gens++;
            if (gens[g].grounded) st.confirmed_gens++;
            if (gens[g].refute_count >= 5) st.refuted_gens++;
        }
        for (int q = 0; q < MAX_INQ; ++q) {
            if (inq[q].status == REQ_OPEN) st.open_inquiries++;
            else if (inq[q].status == REQ_WAITING) st.waiting_inquiries++;
            else if (inq[q].status == REQ_RESOLVED) st.resolved_inquiries++;
            else if (inq[q].status == REQ_REFUTED) st.refuted_inquiries++;
        }
        return st;
    }

    std::vector<InquiryRequest> open_inquiries_ro() const {
        std::vector<InquiryRequest> out;
        for (int q = 0; q < MAX_INQ; ++q)
            if (inq[q].status == REQ_OPEN || inq[q].status == REQ_WAITING) out.push_back(inq[q]);
        return out;
    }

    // Serialize FULL consequential state deterministically (for atomic CH01 & bit-exact parity!)
    std::vector<uint8_t> serialize_state_ro() const {
        ByteWriter w;
        w.put(cfg);
        w.put(num_trunks); w.put(tr_mismatch_streak); w.put_vec(trunks);
        w.put_vec(role); w.put_vec(grounded); w.put_vec(ep_class);
        w.put_vec(parent_trunk); w.put_vec(twin_idx); w.put_vec(explained_by_gen);
        w.put_vec(eval_tests); w.put_vec(last_gen_ver); w.put_vec(anc_count); w.put_vec(twin_revisions);
        w.put_vec(rho); w.put_vec(r2_ema); w.put_vec(doubt); w.put_vec(refractory);
        w.put_vec(raw_sbi); w.put_vec(modg_sbi); w.put_vec(modg_spr2);
        w.put_vec(src_claim_sign); w.put_vec(src_claim_id);
        w.put_vec(center); w.put_vec(b_mean); w.put_vec(anc_x); w.put_vec(anc_y);
        w.put_vec(anc_occ); w.put_vec(alpha); w.put_vec(gate_w); w.put_vec(dual_dirty);
        w.put_vec(nbr); w.put_vec(nbr_cnt);
        w.put(num_gens); w.put(gen_version); w.put_vec(gens);
        w.put_vec(inq); w.put_vec(source_cred);
        w.put(h_live); w.put(last_z); w.put(has_last_z);
        w.put(next_req_id); w.put(next_occ_id); w.put(phys_ms);
        uint32_t qc_len = (uint32_t)q_curr.size();
        uint32_t qn_len = (uint32_t)q_next.size();
        w.put(qc_len); w.put_vec(q_curr);
        w.put(qn_len); w.put_vec(q_next);
        w.put_vec(in_curr_q); w.put_vec(in_next_q);
        w.put(total_obs); w.put(total_endo_rounds); w.put(total_endo_active_units);
        w.put(capacity_exhausted); w.put(buried_exposed); w.put(curv_exposed);
        w.put(twin_revisions_total); w.put(exc_promoted); w.put(inq_emitted);
        return w.buf;
    }

    uint64_t state_hash_ro() const {
        auto buf = serialize_state_ro();
        return fnv1a64(buf.data(), buf.size());
    }

    bool save_checkpoint(const std::string& path) const {
        auto payload = serialize_state_ro();
        return write_atomic_checkpoint(path, K, payload);
    }

    bool load_checkpoint(const std::string& path, int device_id = 0) {
        std::vector<uint8_t> payload;
        // Peek K from header first
        FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) return false;
        CheckpointHeader hdr;
        bool ok_h = (std::fread(&hdr, sizeof(hdr), 1, f) == 1);
        std::fclose(f);
        if (!ok_h || hdr.magic != CH_MAGIC || hdr.K <= 0 || hdr.K > 16384) return false;
        if (!read_validated_checkpoint(path, hdr.K, payload)) return false;

        MediumConfig tmp_cfg;
        tmp_cfg.K = hdr.K;
        init(tmp_cfg, device_id);

        ByteReader r(payload.data(), payload.size());
        bool ok = true;
        ok &= r.get(cfg);
        ok &= r.get(num_trunks) && r.get(tr_mismatch_streak) && r.get_vec(trunks, P_MAX);
        ok &= r.get_vec(role, K) && r.get_vec(grounded, K) && r.get_vec(ep_class, K);
        ok &= r.get_vec(parent_trunk, K) && r.get_vec(twin_idx, K) && r.get_vec(explained_by_gen, K);
        ok &= r.get_vec(eval_tests, K) && r.get_vec(last_gen_ver, K) && r.get_vec(anc_count, K) && r.get_vec(twin_revisions, K);
        ok &= r.get_vec(rho, K) && r.get_vec(r2_ema, K) && r.get_vec(doubt, K) && r.get_vec(refractory, K);
        ok &= r.get_vec(raw_sbi, K) && r.get_vec(modg_sbi, K) && r.get_vec(modg_spr2, K);
        ok &= r.get_vec(src_claim_sign, K) && r.get_vec(src_claim_id, K);
        ok &= r.get_vec(center, (size_t)K * D) && r.get_vec(b_mean, (size_t)K * D);
        ok &= r.get_vec(anc_x, (size_t)K * N_ANC * D) && r.get_vec(anc_y, (size_t)K * N_ANC * D);
        ok &= r.get_vec(anc_occ, (size_t)K * N_ANC) && r.get_vec(alpha, (size_t)K * N_ANC * D);
        ok &= r.get_vec(gate_w, (size_t)K * D) && r.get_vec(dual_dirty, K);
        ok &= r.get_vec(nbr, (size_t)K * MAX_NBR) && r.get_vec(nbr_cnt, K);
        ok &= r.get(num_gens) && r.get(gen_version) && r.get_vec(gens, MAX_GENS);
        ok &= r.get_vec(inq, MAX_INQ) && r.get_vec(source_cred, MAX_SOURCES);
        ok &= r.get(h_live) && r.get(last_z) && r.get(has_last_z);
        ok &= r.get(next_req_id) && r.get(next_occ_id) && r.get(phys_ms);
        uint32_t qc_len = 0, qn_len = 0;
        ok &= r.get(qc_len);
        if (!ok || qc_len > (uint32_t)K) return false;
        ok &= r.get_vec(q_curr, qc_len);
        ok &= r.get(qn_len);
        if (!ok || qn_len > (uint32_t)K) return false;
        ok &= r.get_vec(q_next, qn_len);
        ok &= r.get_vec(in_curr_q, K) && r.get_vec(in_next_q, K);
        ok &= r.get(total_obs) && r.get(total_endo_rounds) && r.get(total_endo_active_units);
        ok &= r.get(capacity_exhausted) && r.get(buried_exposed) && r.get(curv_exposed);
        ok &= r.get(twin_revisions_total) && r.get(exc_promoted) && r.get(inq_emitted);
        if (!ok || !r.at_eof()) return false;
        if (cfg.K != K || num_trunks < 1 || num_trunks > P_MAX || num_gens < 0 || num_gens > MAX_GENS) return false;
        // Fail-closed structural integrity validation (roles, references, queue membership, finiteness)
        for (int k = 0; k < K; ++k) {
            if (role[k] > CHART_RETRO_TWIN || anc_count[k] < 0) return false;
            if (parent_trunk[k] < -1 || parent_trunk[k] >= num_trunks) return false;
            if (twin_idx[k] < -1 || twin_idx[k] >= K) return false;
            if (explained_by_gen[k] < -1 || explained_by_gen[k] >= num_gens) return false;
            if (nbr_cnt[k] < 0 || nbr_cnt[k] > MAX_NBR) return false;
            for (int m = 0; m < nbr_cnt[k]; ++m) {
                int nb = nbr[(size_t)k * MAX_NBR + m];
                if (nb < 0 || nb >= K) return false;
            }
        }
        std::vector<uint8_t> seen_c(K, 0), seen_n(K, 0);
        for (int k : q_curr) {
            if (k < 0 || k >= K || seen_c[k] || !in_curr_q[k]) return false;
            seen_c[k] = 1;
        }
        for (int k : q_next) {
            if (k < 0 || k >= K || seen_n[k] || !in_next_q[k]) return false;
            seen_n[k] = 1;
        }
        for (int k = 0; k < K; ++k) {
            if ((in_curr_q[k] != 0) != (seen_c[k] != 0)) return false;
            if ((in_next_q[k] != 0) != (seen_n[k] != 0)) return false;
        }
        if (!stats_ro().all_finite) return false;
        return true;
    }

private:
    void sync_h2d_for_endo() {
        CH_CUDA_CHECK(cudaSetDevice(gpu_id));
        CH_CUDA_CHECK(cudaMemcpy(dev.d_trunks, trunks.data(), sizeof(RegionalTrunk) * P_MAX, cudaMemcpyHostToDevice));
        CH_CUDA_CHECK(cudaMemcpy(dev.role, role.data(), sizeof(uint8_t) * K, cudaMemcpyHostToDevice));
        CH_CUDA_CHECK(cudaMemcpy(dev.anc_count, anc_count.data(), sizeof(int) * K, cudaMemcpyHostToDevice));
        CH_CUDA_CHECK(cudaMemcpy(dev.parent_trunk, parent_trunk.data(), sizeof(int) * K, cudaMemcpyHostToDevice));
        CH_CUDA_CHECK(cudaMemcpy(dev.twin_idx, twin_idx.data(), sizeof(int) * K, cudaMemcpyHostToDevice));
        CH_CUDA_CHECK(cudaMemcpy(dev.explained_by_gen, explained_by_gen.data(), sizeof(int) * K, cudaMemcpyHostToDevice));
        CH_CUDA_CHECK(cudaMemcpy(dev.eval_tests, eval_tests.data(), sizeof(int) * K, cudaMemcpyHostToDevice));
        CH_CUDA_CHECK(cudaMemcpy(dev.center, center.data(), sizeof(float) * (size_t)K * D, cudaMemcpyHostToDevice));
        CH_CUDA_CHECK(cudaMemcpy(dev.anc_x, anc_x.data(), sizeof(float) * (size_t)K * N_ANC * D, cudaMemcpyHostToDevice));
        CH_CUDA_CHECK(cudaMemcpy(dev.anc_y, anc_y.data(), sizeof(float) * (size_t)K * N_ANC * D, cudaMemcpyHostToDevice));
        CH_CUDA_CHECK(cudaMemcpy(dev.alpha, alpha.data(), sizeof(float) * (size_t)K * N_ANC * D, cudaMemcpyHostToDevice));
        CH_CUDA_CHECK(cudaMemcpy(dev.d_gens, gens.data(), sizeof(Generator) * MAX_GENS, cudaMemcpyHostToDevice));
    }

    void emit_inquiry(int chart_id, int tw_id, InqOrigin orig, float d_val, const float* axis) {
        // Avoid duplicate open/waiting inquiry on same chart & origin
        for (int q = 0; q < MAX_INQ; ++q) {
            if ((inq[q].status == REQ_OPEN || inq[q].status == REQ_WAITING) &&
                inq[q].chart_id == chart_id && inq[q].origin == orig)
                return;
        }
        int slot = -1;
        for (int q = 0; q < MAX_INQ; ++q) {
            if (inq[q].status == REQ_EMPTY || inq[q].status == REQ_RESOLVED || inq[q].status == REQ_REFUTED) {
                slot = q; break;
            }
        }
        if (slot < 0) return;
        InquiryRequest r{};
        r.req_id = next_req_id++;
        r.chart_id = chart_id;
        r.twin_id = tw_id;
        r.origin = orig;
        r.status = REQ_OPEN;
        r.urgency = d_val;
        r.doubt = d_val;
        r.created_ms = phys_ms;
        std::memcpy(r.center, center.data() + (size_t)chart_id * D, sizeof(float) * D);
        std::memcpy(r.query_dir, axis, sizeof(float) * D);
        inq[slot] = r;
        inq_emitted++;
    }

    void promote_exception_axis(const float* axis, int src_chart) {
        float nrm = sqrtf(vnorm2(axis) + 1e-12f);
        float u[D];
        for (int d = 0; d < D; ++d) u[d] = axis[d] / nrm;
        // Deduplicate against existing generators
        for (int g = 0; g < num_gens; ++g) {
            if ((gens[g].kind == GEN_DIFF || gens[g].kind == GEN_EXC) && fabsf(vdot(gens[g].db, u)) > 0.90f)
                return;
        }
        if (num_gens >= MAX_GENS) { capacity_exhausted++; return; }
        int g = num_gens++;
        gens[g] = Generator{};
        gens[g].kind = GEN_EXC;
        gens[g].grounded = 1; // Promoted ONLY after prospective confirmation!
        gens[g].src_a = src_chart;
        gens[g].depth = 2;
        gens[g].support = 1;
        gens[g].created_ms = phys_ms;
        gens[g].db_norm = 1.0f;
        std::memcpy(gens[g].db, u, sizeof(float) * D);
        gen_version++;
        exc_promoted++;
        // Wake empirical charts so newly promoted exception axis can expose deeper anomalies (G^(1)->G^(2)!)
        for (int k = 0; k < K; ++k) {
            if (role[k] == CHART_EMPIRICAL && anc_count[k] >= 12) enqueue_curr(k);
        }
    }

    // Localized O(M * MAX_NBR) invariant difference-generator extraction (NO O(M^4) quartic scan!)
    bool extract_localized_diff_generators() {
        struct Edge { int i, j; float dc[D], db[D], dc_n, db_n; };
        std::vector<Edge> edges;
        edges.reserve(256);
        for (int i = 0; i < K; ++i) {
            if (role[i] != CHART_EMPIRICAL || anc_count[i] < 8) continue;
            for (int m = 0; m < nbr_cnt[i]; ++m) {
                int j = nbr[(size_t)i * MAX_NBR + m];
                if (j <= i || role[j] != CHART_EMPIRICAL || anc_count[j] < 8) continue;
                Edge e; e.i = i; e.j = j;
                for (int d = 0; d < D; ++d) {
                    e.dc[d] = center[(size_t)j * D + d] - center[(size_t)i * D + d];
                    e.db[d] = b_mean[(size_t)j * D + d] - b_mean[(size_t)i * D + d];
                }
                e.dc_n = sqrtf(vnorm2(e.dc) + 1e-12f);
                e.db_n = sqrtf(vnorm2(e.db) + 1e-12f);
                if (e.db_n > 0.15f) edges.push_back(e);
            }
        }
        bool added = false;
        int E = (int)edges.size();
        for (int a = 0; a < E && num_gens < MAX_GENS; ++a) {
            int sup = 0;
            float avg_dc[D] = {0}, avg_db[D] = {0};
            for (int d = 0; d < D; ++d) { avg_dc[d] = edges[a].dc[d]; avg_db[d] = edges[a].db[d]; }
            for (int b = a + 1; b < E; ++b) {
                if (edges[a].i == edges[b].i || edges[a].j == edges[b].j ||
                    edges[a].i == edges[b].j || edges[a].j == edges[b].i) continue;
                float cos_b = vdot(edges[a].db, edges[b].db) / (edges[a].db_n * edges[b].db_n);
                float cos_c = vdot(edges[a].dc, edges[b].dc) / (edges[a].dc_n * edges[b].dc_n);
                if (cos_b > cfg.diff_cos_thresh && cos_c > 0.65f) {
                    sup++;
                    for (int d = 0; d < D; ++d) { avg_dc[d] += edges[b].dc[d]; avg_db[d] += edges[b].db[d]; }
                } else if (cos_b < -cfg.diff_cos_thresh && cos_c < -0.65f) {
                    sup++;
                    for (int d = 0; d < D; ++d) { avg_dc[d] -= edges[b].dc[d]; avg_db[d] -= edges[b].db[d]; }
                }
            }
            if (sup >= 1) {
                float inv_cnt = 1.0f / (float)(sup + 1);
                for (int d = 0; d < D; ++d) { avg_dc[d] *= inv_cnt; avg_db[d] *= inv_cnt; }
                float nrm = sqrtf(vnorm2(avg_db) + 1e-12f);
                float u_db[D];
                for (int d = 0; d < D; ++d) u_db[d] = avg_db[d] / nrm;
                bool dup = false;
                for (int g = 0; g < num_gens; ++g) {
                    if ((gens[g].kind == GEN_DIFF || gens[g].kind == GEN_EXC) && fabsf(vdot(gens[g].db, u_db)) > 0.90f) {
                        dup = true; break;
                    }
                }
                if (!dup) {
                    int g = num_gens++;
                    gens[g] = Generator{};
                    gens[g].kind = GEN_DIFF;
                    gens[g].grounded = 1; // Supported by >= 2 disjoint empirical chart pairs
                    gens[g].src_a = edges[a].i;
                    gens[g].src_b = edges[a].j;
                    gens[g].depth = 1;
                    gens[g].support = sup + 1;
                    gens[g].created_ms = phys_ms;
                    gens[g].db_norm = nrm;
                    std::memcpy(gens[g].dc, avg_dc, sizeof(float) * D);
                    std::memcpy(gens[g].db, u_db, sizeof(float) * D);
                    gen_version++;
                    added = true;
                }
            }
        }
        return added;
    }
};

} // namespace ch
