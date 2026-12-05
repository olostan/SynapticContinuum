#include "wp04_kc_arf.hpp"

#include <atomic>
#include <cmath>
#include <thread>
#include <vector>

using namespace wp04_kc;

extern "C" {

int32_t wp04_arf_param_count(const ARFConfigC* cfg) {
    return arf_param_count(*cfg);
}

void wp04_arf_run_episode(
    const ARFConfigC* cfg,
    const float* raw_params,
    const float* obs_seq,
    int32_t T,
    int32_t idle_steps,
    int32_t lesion,
    float* out_probs,
    float* out_final_state,
    float* out_idle_mean,
    int32_t* out_emissions_per_tick,
    float* out_final_z,
    float* out_final_m
) {
    ARFWorkspace ws;
    ws.reserve(*cfg, 1);
    ARFParamView v = bind_and_clip_params(raw_params, *cfg, ws.clipped_params);
    precompute_static_tables(v, *cfg, ws);
    run_episode_kernel(
        v, *cfg, ws, obs_seq, T, idle_steps, lesion, true,
        out_probs, out_final_state, out_idle_mean, out_emissions_per_tick, out_final_z
    );
    if (out_final_m) {
        std::memcpy(out_final_m, ws.m.data(), sizeof(float) * cfg->num_units * 2);
    }
}

// Evaluate P candidates in parallel across num_threads C++20 worker threads.
// Zero Python crossings during evaluation; deterministic index order.
void wp04_arf_eval_candidates(
    const ARFConfigC* cfg,
    const ObjectiveDataC* obj,
    const float* flat_candidates, // [num_cands * param_count]
    int32_t num_cands,
    int32_t num_threads,
    double* out_losses            // [num_cands]
) {
    int32_t P_dim = arf_param_count(*cfg);
    int32_t nt = num_threads < 1 ? 1 : (num_threads > num_cands ? num_cands : num_threads);

    if (nt == 1) {
        ARFWorkspace ws;
        ws.reserve(*cfg, obj->M);
        for (int32_t c_idx = 0; c_idx < num_cands; ++c_idx) {
            out_losses[c_idx] = eval_candidate_objective(
                flat_candidates + static_cast<size_t>(c_idx) * P_dim, *cfg, *obj, ws
            );
        }
        return;
    }

    std::atomic<int32_t> next_idx{0};
    std::vector<std::thread> workers;
    workers.reserve(nt);
    for (int32_t t = 0; t < nt; ++t) {
        workers.emplace_back([&]() {
            ARFWorkspace ws;
            ws.reserve(*cfg, obj->M);
            while (true) {
                int32_t c_idx = next_idx.fetch_add(1, std::memory_order_relaxed);
                if (c_idx >= num_cands) break;
                out_losses[c_idx] = eval_candidate_objective(
                    flat_candidates + static_cast<size_t>(c_idx) * P_dim, *cfg, *obj, ws
                );
            }
        });
    }
    for (auto& th : workers) th.join();
}

// Fast native C++20 GRU candidate evaluator for Arm A7 (parameter-matched H=29)
void wp04_gru_eval_candidates(
    int32_t hidden_dim,
    int32_t obs_dim,
    int32_t num_classes,
    int32_t M,
    const float* obs_concat,
    const int32_t* ep_offsets,
    const int32_t* ep_lengths,
    const int32_t* oracle_y,
    const float* flat_candidates,
    int32_t num_cands,
    int32_t num_threads,
    double* out_losses
) {
    int32_t H = hidden_dim;
    int32_t D = obs_dim;
    int32_t C = num_classes;
    int32_t in_dim = D + H;
    int32_t P_dim = 3 * (H * in_dim + H) + C * H + C;
    int32_t nt = num_threads < 1 ? 1 : (num_threads > num_cands ? num_cands : num_threads);

    auto eval_one = [&](int32_t c_idx) -> double {
        const float* raw = flat_candidates + static_cast<size_t>(c_idx) * P_dim;
        std::vector<float> p(P_dim);
        for (int32_t i = 0; i < P_dim; ++i) p[i] = clampf(raw[i], -3.0f, 3.0f);

        int32_t off = 0;
        const float* W_z = p.data() + off; off += H * in_dim;
        const float* b_z = p.data() + off; off += H;
        const float* W_r = p.data() + off; off += H * in_dim;
        const float* b_r = p.data() + off; off += H;
        const float* W_h = p.data() + off; off += H * in_dim;
        const float* b_h = p.data() + off; off += H;
        const float* W_out = p.data() + off; off += C * H;
        const float* b_out = p.data() + off;

        std::vector<float> h(H), xh(in_dim), xrh(in_dim), z_gate(H), r_gate(H);
        double ce = 0.0;
        for (int32_t i = 0; i < M; ++i) {
            std::fill(h.begin(), h.end(), 0.0f);
            int32_t T = ep_lengths[i];
            const float* obs_i = obs_concat + ep_offsets[i] * D;
            for (int32_t t = 0; t < T; ++t) {
                const float* ot = obs_i + t * D;
                std::memcpy(xh.data(), ot, sizeof(float) * D);
                std::memcpy(xh.data() + D, h.data(), sizeof(float) * H);
                for (int32_t r = 0; r < H; ++r) {
                    const float* wz = W_z + r * in_dim;
                    const float* wr = W_r + r * in_dim;
                    float az = b_z[r], ar = b_r[r];
                    for (int32_t k = 0; k < in_dim; ++k) {
                        az += wz[k] * xh[k];
                        ar += wr[k] * xh[k];
                    }
                    az = clampf(az, -15.0f, 15.0f);
                    ar = clampf(ar, -15.0f, 15.0f);
                    z_gate[r] = 1.0f / (1.0f + std::exp(-az));
                    r_gate[r] = 1.0f / (1.0f + std::exp(-ar));
                }
                std::memcpy(xrh.data(), ot, sizeof(float) * D);
                for (int32_t r = 0; r < H; ++r) xrh[D + r] = r_gate[r] * h[r];
                for (int32_t r = 0; r < H; ++r) {
                    const float* wh = W_h + r * in_dim;
                    float ah = b_h[r];
                    for (int32_t k = 0; k < in_dim; ++k) ah += wh[k] * xrh[k];
                    float ht = std::tanh(ah);
                    h[r] = (1.0f - z_gate[r]) * h[r] + z_gate[r] * ht;
                }
            }
            float logits[16];
            float max_l = -1e30f;
            for (int32_t cls = 0; cls < C; ++cls) {
                const float* wo = W_out + cls * H;
                float acc = b_out[cls];
                for (int32_t r = 0; r < H; ++r) acc += wo[r] * h[r];
                logits[cls] = acc;
                if (acc > max_l) max_l = acc;
            }
            float se = 0.0f;
            for (int32_t cls = 0; cls < C; ++cls) {
                logits[cls] = std::exp(logits[cls] - max_l);
                se += logits[cls];
            }
            double prob_true = static_cast<double>(logits[oracle_y[i]] / (se + 1e-12f));
            if (prob_true < 1e-6) prob_true = 1e-6;
            ce -= std::log(prob_true);
        }
        return ce / static_cast<double>(M);
    };

    if (nt == 1) {
        for (int32_t i = 0; i < num_cands; ++i) out_losses[i] = eval_one(i);
        return;
    }
    std::atomic<int32_t> next_idx{0};
    std::vector<std::thread> workers;
    workers.reserve(nt);
    for (int32_t t = 0; t < nt; ++t) {
        workers.emplace_back([&]() {
            while (true) {
                int32_t idx = next_idx.fetch_add(1, std::memory_order_relaxed);
                if (idx >= num_cands) break;
                out_losses[idx] = eval_one(idx);
            }
        });
    }
    for (auto& th : workers) th.join();
}

} // extern "C"
