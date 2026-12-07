#include "common.hpp"
#include "so03_pool.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace exp0012;

namespace {

constexpr int D_IN = 512;
constexpr int N_DOM = 3;
constexpr uint32_t K_SENS = 24;
constexpr uint32_t T_STIM = 12;
constexpr uint32_t T_IDLE_DEFAULT = 600;

struct Dataset {
    uint32_t n = 0;
    uint32_t dim = 0;
    std::vector<float> img_zca;
    std::vector<int32_t> labels;
    std::vector<uint8_t> is_train;
    std::vector<int32_t> qwen_pred;

    bool load(const std::string& path) {
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) return false;
        ifs.read(reinterpret_cast<char*>(&n), sizeof(n));
        ifs.read(reinterpret_cast<char*>(&dim), sizeof(dim));
        if (!ifs || n != 270 || dim != D_IN) return false;
        img_zca.resize(n * dim);
        labels.resize(n);
        is_train.resize(n);
        qwen_pred.resize(n);
        ifs.read(reinterpret_cast<char*>(img_zca.data()), n * dim * sizeof(float));
        ifs.read(reinterpret_cast<char*>(labels.data()), n * sizeof(int32_t));
        ifs.read(reinterpret_cast<char*>(is_train.data()), n * sizeof(uint8_t));
        ifs.read(reinterpret_cast<char*>(qwen_pred.data()), n * sizeof(int32_t));
        return static_cast<bool>(ifs);
    }
};

struct RoundMetrics {
    double b_d[N_DOM]{};
    double b_all = 0.0;
    double a_d[N_DOM]{};
    double a_all = 0.0;
    double a_brier = 0.0;
};

inline void softmax3(const float logits[3], float probs[3]) {
    float m = std::max({logits[0], logits[1], logits[2]});
    float s = 0.0f;
    for (int c = 0; c < 3; ++c) {
        probs[c] = std::exp(std::clamp(logits[c] - m, -30.0f, 30.0f));
        s += probs[c];
    }
    for (int c = 0; c < 3; ++c) probs[c] /= std::max(1e-8f, s);
}

inline int argmax3(const float v[3]) {
    int best = 0;
    if (v[1] > v[best]) best = 1;
    if (v[2] > v[best]) best = 2;
    return best;
}

struct SCMultiHopMedium {
    uint32_t W_PA = 128;
    uint32_t H_PA = 64;
    uint32_t N_PA = 8192;
    uint32_t K_REC = 384;
    float scale_n = 2.0f;
    float sqrt_scale = 1.41421356f;

    std::vector<uint16_t> sens_idx;
    std::vector<float>    sens_sgn;
    std::vector<uint32_t> rec_src;

    std::vector<float> u, a, x_stp, h_exc, e_pre;
    std::vector<float> u_n;
    std::vector<float> vals_buf, noise_buf;

    std::vector<float> w_rec_fast;
    std::vector<float> w_rec_cons;
    std::vector<float> w_fast;
    std::vector<float> w_slow;
    std::vector<float> m_prot;

    Rng rng;

    void init(uint64_t seed, uint32_t w_pa, uint32_t h_pa, uint32_t k_rec) {
        W_PA = w_pa; H_PA = h_pa; N_PA = w_pa * h_pa; K_REC = k_rec;
        scale_n = static_cast<float>(N_PA) / 4096.0f;
        sqrt_scale = std::sqrt(scale_n);
        rng = Rng(seed);
        sens_idx.resize(N_PA * K_SENS);
        sens_sgn.resize(N_PA * K_SENS);
        for (uint32_t i = 0; i < N_PA; ++i) {
            for (uint32_t k = 0; k < K_SENS; ++k) {
                sens_idx[i * K_SENS + k] = static_cast<uint16_t>(rng.randint(D_IN));
                sens_sgn[i * K_SENS + k] = (rng.next_u32() & 1u) ? 1.0f : -1.0f;
            }
        }
        rec_src.resize(N_PA * K_REC);
        for (uint32_t i = 0; i < N_PA; ++i) {
            for (uint32_t k = 0; k < K_REC; ++k) {
                uint32_t j = rng.randint(N_PA);
                if (j == i) j = (i + 1) % N_PA;
                rec_src[i * K_REC + k] = j;
            }
        }
        reset_fast_state();
        w_rec_fast.assign(N_PA * K_REC, 0.0f);
        w_rec_cons.assign(N_PA * K_REC, 0.0005f * (256.0f / static_cast<float>(K_REC)));
        w_fast.assign(N_DOM * N_PA, 0.0f);
        w_slow.assign(N_DOM * N_PA, 0.0f);
        m_prot.assign(N_DOM * N_PA, 0.0f);
    }

    void reset_fast_state() {
        u.assign(N_PA, 0.0f); a.assign(N_PA, 0.0f);
        x_stp.assign(N_PA, 1.0f); h_exc.assign(N_PA, 1.0f);
        e_pre.assign(N_PA, 0.0f); u_n.assign(N_PA, 0.0f);
        vals_buf.resize(N_PA); noise_buf.resize(N_PA);
    }

    void step_sheet(const float* x, PersistentPool& pool, float noise_std = 0.0f,
                    bool sham_scramble = false, bool zero_rec = false, float rec_gain_override = -1.0f) {
        float mean_a = 0.0f;
        for (uint32_t i = 0; i < N_PA; ++i) mean_a += a[i];
        mean_a /= static_cast<float>(N_PA);

        const float alpha_u = 0.45f;
        const float sens_gain = 1.60f;
        const float k_scale = 256.0f / static_cast<float>(K_REC);
        const float rec_gain = (rec_gain_override >= 0.0f)
            ? (rec_gain_override * sqrt_scale * k_scale)
            : (((x == nullptr) ? 2.80f : 0.45f) * sqrt_scale * k_scale);
        const float g_inh = 2.40f * sqrt_scale;
        const float inv_sqrt_k = 1.0f / std::sqrt(static_cast<float>(K_SENS));

        const bool use_noise = (noise_std > 0.0f);
        if (use_noise) {
            for (uint32_t i = 0; i < N_PA; ++i) noise_buf[i] = rng.normal_f() * noise_std;
        }

        pool.parallel_for(N_PA, [&](uint32_t lo, uint32_t hi, uint32_t) {
            for (uint32_t i = lo; i < hi; ++i) {
                float s_in = 0.0f;
                if (x != nullptr) {
                    const uint16_t* idx = &sens_idx[i * K_SENS];
                    const float* sgn = &sens_sgn[i * K_SENS];
                    float dot = 0.0f;
                    for (uint32_t k = 0; k < K_SENS; ++k) dot += sgn[k] * x[idx[k]];
                    s_in = sens_gain * dot * inv_sqrt_k;
                }
                float r_in = 0.0f;
                if (!zero_rec) {
                    const uint32_t* rsrc = &rec_src[i * K_REC];
                    const float* rwf = &w_rec_fast[i * K_REC];
                    const float* rwc = &w_rec_cons[i * K_REC];
                    if (!sham_scramble) {
                        for (uint32_t k = 0; k < K_REC; ++k) {
                            uint32_t j = rsrc[k];
                            r_in += (rwf[k] + rwc[k]) * a[j] * x_stp[j];
                        }
                    } else {
                        for (uint32_t k = 0; k < K_REC; ++k) {
                            uint32_t j = (rsrc[k] + 137u * k + 17u) % N_PA;
                            r_in += (rwf[k] + rwc[k]) * a[j] * x_stp[j];
                        }
                    }
                }
                float drive = s_in + rec_gain * r_in - g_inh * mean_a;
                if (x == nullptr) {
                    drive += 0.22f * h_exc[i] * h_exc[i] + (use_noise ? noise_buf[i] : 0.0f);
                }
                u_n[i] = (1.0f - alpha_u) * u[i] + alpha_u * drive;
                x_stp[i] = std::clamp(x_stp[i] + 0.05f * (1.0f - x_stp[i]) - 0.14f * sqrt_scale * a[i], 0.05f, 1.0f);
                if (x == nullptr) {
                    h_exc[i] = std::clamp(h_exc[i] + 0.010f * (1.0f - h_exc[i]) - 0.20f * sqrt_scale * a[i], 0.0f, 1.2f);
                }
            }
        });
        std::swap(u, u_n);

        std::copy(u.begin(), u.end(), vals_buf.begin());
        const uint32_t k_win = N_PA * 5 / 100;
        std::nth_element(vals_buf.begin(), vals_buf.end() - k_win, vals_buf.end());
        float th = std::max(0.05f, *(vals_buf.end() - k_win));

        float norm2 = 0.0f;
        for (uint32_t i = 0; i < N_PA; ++i) {
            float act = (u[i] > th) ? (u[i] - th) : 0.0f;
            a[i] = act;
            norm2 += act * act;
        }
        float inv_norm = 1.0f / std::sqrt(std::max(1e-6f, norm2));
        for (uint32_t i = 0; i < N_PA; ++i) {
            a[i] *= inv_norm;
            e_pre[i] = 0.85f * e_pre[i] + a[i];
        }
    }

    void encode_input(const float* x, PersistentPool& pool, bool reset_u = true, float rec_g = -1.0f) {
        if (reset_u) {
            u.assign(N_PA, 0.0f); a.assign(N_PA, 0.0f);
            x_stp.assign(N_PA, 1.0f); e_pre.assign(N_PA, 0.0f);
        }
        for (uint32_t t = 0; t < T_STIM; ++t) step_sheet(x, pool, 0.0f, false, false, rec_g);
    }

    void learn_ab_transition(const float* x_a, const float* x_b, PersistentPool& pool) {
        encode_input(x_a, pool, true, 0.0f);
        std::vector<float> a_src = a;
        encode_input(x_b, pool, false, 0.0f);
        const float dw_scale = 10.0f * scale_n;
        const float w_rec_budget = 6.0f * (static_cast<float>(K_REC) / 384.0f);
        pool.parallel_for(N_PA, [&](uint32_t lo, uint32_t hi, uint32_t) {
            for (uint32_t i = lo; i < hi; ++i) {
                if (a[i] <= 1e-4f) continue;
                const uint32_t* rsrc = &rec_src[i * K_REC];
                float* rwf = &w_rec_fast[i * K_REC];
                float* rwc = &w_rec_cons[i * K_REC];
                float sum_f = 0.0f, sum_c = 0.0f;
                for (uint32_t k = 0; k < K_REC; ++k) {
                    uint32_t j = rsrc[k];
                    float dw = dw_scale * a[i] * a_src[j];
                    rwf[k] = std::clamp(rwf[k] + dw, 0.0f, 0.45f);
                    rwc[k] = std::clamp(rwc[k] + 0.10f * dw, 0.0f, 0.45f);
                    sum_f += rwf[k];
                    sum_c += rwc[k];
                }
                if (sum_f > w_rec_budget) {
                    float s = w_rec_budget / sum_f;
                    for (uint32_t k = 0; k < K_REC; ++k) rwf[k] *= s;
                }
                if (sum_c > w_rec_budget) {
                    float s = w_rec_budget / sum_c;
                    for (uint32_t k = 0; k < K_REC; ++k) rwc[k] *= s;
                }
            }
        });
    }

    void predict_probs(float probs[3]) const {
        float logits[3] = {0.0f, 0.0f, 0.0f};
        for (int c = 0; c < N_DOM; ++c) {
            const float* wf = &w_fast[c * N_PA];
            const float* ws = &w_slow[c * N_PA];
            double acc = 0.0;
            for (uint32_t i = 0; i < N_PA; ++i) {
                acc += static_cast<double>(wf[i] + ws[i]) * static_cast<double>(a[i]);
            }
            logits[c] = static_cast<float>(acc) * 6.0f;
        }
        softmax3(logits, probs);
    }

    // Per-class homeostatic readout normalization so one active domain never drowns out dormant domains
    void normalize_readout_l2(float target_norm = 1.20f) {
        for (int c = 0; c < N_DOM; ++c) {
            float* ws = &w_slow[c * N_PA];
            double n2 = 0.0;
            for (uint32_t i = 0; i < N_PA; ++i) n2 += static_cast<double>(ws[i]) * ws[i];
            if (n2 > 0.05) {
                float norm = static_cast<float>(std::sqrt(n2));
                if (norm > target_norm) {
                    float s = target_norm / norm;
                    for (uint32_t i = 0; i < N_PA; ++i) ws[i] *= s;
                }
            }
        }
    }

    void learn_bc(const float* x_b, int target, bool is_teacher, PersistentPool& pool) {
        encode_input(x_b, pool, true, 0.0f);
        float probs[3];
        predict_probs(probs);
        float err[3];
        for (int c = 0; c < N_DOM; ++c) err[c] = ((c == target) ? 1.0f : 0.0f) - probs[c];

        const float eta_f = is_teacher ? 0.65f : 0.90f;
        const float eta_s = is_teacher ? 0.22f : 0.22f;
        const float core_th = 0.03f / sqrt_scale;

        for (int c = 0; c < N_DOM; ++c) {
            float* wf = &w_fast[c * N_PA];
            float* ws = &w_slow[c * N_PA];
            float* mp = &m_prot[c * N_PA];
            float ec = err[c];
            bool contradicted = (!is_teacher && ec < -0.20f);
            bool confirmed = (!is_teacher && c == target);

            for (uint32_t i = 0; i < N_PA; ++i) {
                float ai = a[i];
                if (ai <= 1e-4f) continue;
                wf[i] = std::clamp(wf[i] + eta_f * ec * ai, -1.5f, 1.5f);
                float prot_factor = 1.0f - 0.96f * mp[i];
                if (contradicted) {
                    ws[i] += eta_s * 1.80f * prot_factor * ec * ai;
                    if (ai > core_th) mp[i] *= 0.60f;
                } else {
                    ws[i] += eta_s * prot_factor * ec * ai;
                    if (confirmed) mp[i] = std::min(1.0f, mp[i] + 0.60f * ai * 5.0f * sqrt_scale);
                }
                ws[i] = std::clamp(ws[i], -0.10f, 1.5f);
            }
        }
        normalize_readout_l2(1.20f);
    }

    enum class IdleMode { INTACT = 0, NO_IDLE, CONSOL_ONLY_NOWAVE, SHAM_SCRAMBLED };

    void run_idle(uint32_t steps, PersistentPool& pool, IdleMode imode) {
        if (imode != IdleMode::NO_IDLE && steps > 0) {
            u.assign(N_PA, 0.0f); a.assign(N_PA, 0.0f);
            x_stp.assign(N_PA, 1.0f); h_exc.assign(N_PA, 1.0f);
            e_pre.assign(N_PA, 0.0f);
            bool sham = (imode == IdleMode::SHAM_SCRAMBLED);
            bool zero_rec = (imode == IdleMode::CONSOL_ONLY_NOWAVE);
            const float act_th = 0.04f / sqrt_scale;
            const float cons_lr = 14.0f * scale_n;

            for (uint32_t t = 0; t < steps; ++t) {
                step_sheet(nullptr, pool, 0.06f, sham, zero_rec);
                if (t % 5 == 4) {
                    if (imode == IdleMode::CONSOL_ONLY_NOWAVE) {
                        float mean_a = 0.0f;
                        for (uint32_t i = 0; i < N_PA; ++i) mean_a += a[i];
                        mean_a /= static_cast<float>(N_PA);
                        pool.parallel_for(N_PA, [&](uint32_t lo, uint32_t hi, uint32_t) {
                            for (uint32_t i = lo; i < hi; ++i) {
                                const float* rwf = &w_rec_fast[i * K_REC];
                                float* rwc = &w_rec_cons[i * K_REC];
                                for (uint32_t k = 0; k < K_REC; ++k) {
                                    // Non-destructive consolidation: only transfer positive fast trace
                                    if (rwf[k] <= 0.02f * rwc[k]) continue;
                                    float dw = 0.08f * mean_a * sqrt_scale * (rwf[k] - 0.02f * rwc[k]);
                                    rwc[k] = std::clamp(rwc[k] + dw, 0.0f, 0.45f);
                                }
                            }
                        });
                    } else {
                        pool.parallel_for(N_PA, [&](uint32_t lo, uint32_t hi, uint32_t) {
                            for (uint32_t i = lo; i < hi; ++i) {
                                if (a[i] <= act_th) continue;
                                const uint32_t* rsrc = &rec_src[i * K_REC];
                                const float* rwf = &w_rec_fast[i * K_REC];
                                float* rwc = &w_rec_cons[i * K_REC];
                                for (uint32_t k = 0; k < K_REC; ++k) {
                                    uint32_t j = sham ? ((rsrc[k] + 137u * k + 17u) % N_PA) : rsrc[k];
                                    if (e_pre[j] <= act_th) continue;
                                    // Non-destructive: never erase dormant A_3->B_3 w_rec_cons when rwf==0!
                                    if (rwf[k] <= 0.02f * rwc[k]) continue;
                                    float dw = cons_lr * a[i] * e_pre[j] * (rwf[k] - 0.02f * rwc[k]);
                                    rwc[k] = std::clamp(rwc[k] + dw, 0.0f, 0.45f);
                                }
                            }
                        });
                        // Balanced dormant-domain generative readout refresh during INTACT_IDLE
                        if (imode == IdleMode::INTACT) {
                            float probs[3];
                            predict_probs(probs);
                            int win_c = argmax3(probs);
                            if (probs[win_c] > 0.65f) {
                                float* ws = &w_slow[win_c * N_PA];
                                for (uint32_t i = 0; i < N_PA; ++i) {
                                    if (a[i] > act_th) {
                                        ws[i] = std::clamp(ws[i] + 0.020f * a[i], -0.10f, 1.5f);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if (imode == IdleMode::INTACT) normalize_readout_l2(1.20f);
        }
        for (float& v : w_fast) v *= 0.15f;
        for (float& v : w_rec_fast) v *= 0.05f;
    }
};

struct RecencyKNN {
    struct Entry { std::vector<float> x; int target; uint64_t step; };
    std::vector<Entry> mem;
    int k = 7;
    float recency_decay = 0.85f;

    void add(const float* x, int target, uint64_t step) {
        mem.push_back({std::vector<float>(x, x + D_IN), target, step});
    }

    void predict_probs(const float* x, float probs[3], uint64_t cur_step) const {
        if (mem.empty()) { probs[0] = probs[1] = probs[2] = 1.0f / 3.0f; return; }
        std::vector<std::pair<float, size_t>> sims;
        sims.reserve(mem.size());
        for (size_t idx = 0; idx < mem.size(); ++idx) {
            float dot = 0.0f;
            for (int d = 0; d < D_IN; ++d) dot += x[d] * mem[idx].x[d];
            sims.push_back({dot, idx});
        }
        int kk = std::min(k, static_cast<int>(sims.size()));
        std::partial_sort(sims.begin(), sims.begin() + kk, sims.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });
        float votes[3] = {0.0f, 0.0f, 0.0f};
        for (int i = 0; i < kk; ++i) {
            size_t idx = sims[i].second;
            float age = static_cast<float>(cur_step - mem[idx].step);
            float rw = std::pow(recency_decay, age);
            float w = std::max(0.01f, sims[i].first + 0.5f) * rw;
            votes[mem[idx].target] += w;
        }
        float s = votes[0] + votes[1] + votes[2];
        for (int c = 0; c < 3; ++c) probs[c] = votes[c] / std::max(1e-8f, s);
    }
};

struct OnlineLinear {
    std::vector<float> w;
    float b[3]{};
    float lr = 0.15f;
    explicit OnlineLinear(float learning_rate) : w(N_DOM * D_IN, 0.0f), lr(learning_rate) {}
    void predict_probs(const float* x, float probs[3]) const {
        float logits[3];
        for (int c = 0; c < N_DOM; ++c) {
            float acc = b[c];
            const float* wc = &w[c * D_IN];
            for (int d = 0; d < D_IN; ++d) acc += wc[d] * x[d];
            logits[c] = acc;
        }
        softmax3(logits, probs);
    }
    void update(const float* x, int target) {
        float probs[3]; predict_probs(x, probs);
        for (int c = 0; c < N_DOM; ++c) {
            float err = ((c == target) ? 1.0f : 0.0f) - probs[c];
            float* wc = &w[c * D_IN];
            for (int d = 0; d < D_IN; ++d) wc[d] += lr * err * x[d];
            b[c] += lr * err;
        }
    }
};

template <typename PredictFn>
RoundMetrics eval_round(const Dataset& ds,
                        const std::vector<uint32_t>& a_test,
                        const std::vector<uint32_t>& b_test,
                        const std::array<int, N_DOM>& expected_targets,
                        PredictFn&& pred_fn) {
    RoundMetrics m;
    int b_ok[N_DOM]{}, b_n[N_DOM]{};
    for (uint32_t idx : b_test) {
        int dom = ds.labels[idx] / 3;
        float probs[3]; pred_fn(&ds.img_zca[idx * D_IN], probs);
        b_n[dom]++;
        if (argmax3(probs) == expected_targets[dom]) b_ok[dom]++;
    }
    for (int d = 0; d < N_DOM; ++d) m.b_d[d] = static_cast<double>(b_ok[d]) / std::max(1, b_n[d]);
    m.b_all = (m.b_d[0] + m.b_d[1] + m.b_d[2]) / 3.0;

    int a_ok[N_DOM]{}, a_n[N_DOM]{};
    double brier = 0.0;
    for (uint32_t idx : a_test) {
        int dom = ds.labels[idx] / 3;
        float probs[3]; pred_fn(&ds.img_zca[idx * D_IN], probs);
        a_n[dom]++;
        if (argmax3(probs) == expected_targets[dom]) a_ok[dom]++;
        for (int c = 0; c < N_DOM; ++c) {
            float diff = probs[c] - ((c == expected_targets[dom]) ? 1.0f : 0.0f);
            brier += static_cast<double>(diff * diff);
        }
    }
    for (int d = 0; d < N_DOM; ++d) m.a_d[d] = static_cast<double>(a_ok[d]) / std::max(1, a_n[d]);
    m.a_all = (m.a_d[0] + m.a_d[1] + m.a_d[2]) / 3.0;
    m.a_brier = brier / std::max<size_t>(1, a_test.size());
    return m;
}

} // namespace

int main(int argc, char** argv) {
    uint32_t w_pa = 128, h_pa = 64, k_rec = 384, n_threads = 0;
    uint64_t seed_start = 6001;
    uint32_t n_seeds = 4;
    std::string data_path = "/tmp/so06_s4/s4_clip_dataset.bin";
    std::string out_json = "/tmp/so06_s4/s4_seq_reversals_v2.json";

    for (int i = 1; i + 1 < argc; i += 2) {
        std::string k = argv[i], v = argv[i + 1];
        if (k == "--w-pa") w_pa = static_cast<uint32_t>(std::stoul(v));
        else if (k == "--h-pa") h_pa = static_cast<uint32_t>(std::stoul(v));
        else if (k == "--k-rec") k_rec = static_cast<uint32_t>(std::stoul(v));
        else if (k == "--threads") n_threads = static_cast<uint32_t>(std::stoul(v));
        else if (k == "--seed-start") seed_start = static_cast<uint64_t>(std::stoull(v));
        else if (k == "--n-seeds") n_seeds = static_cast<uint32_t>(std::stoul(v));
        else if (k == "--data-path") data_path = v;
        else if (k == "--out-json") out_json = v;
    }

    Dataset ds;
    if (!ds.load(data_path)) {
        std::cerr << "Failed to load " << data_path << "\n";
        return 1;
    }

    PersistentPool pool(n_threads, true);
    std::vector<uint64_t> seeds;
    for (uint32_t s = 0; s < n_seeds; ++s) seeds.push_back(seed_start + s);

    const std::array<int, 3> r1_t = {0, 1, 2};
    const std::array<int, 3> r2_t = {0, 0, 2};
    const std::array<int, 3> r3_t = {1, 0, 2};

    std::vector<std::string> names = {
        "Recency-kNN(dec=0.85)",
        "Online-Linear(lr=0.15)",
        "SC-SeqV2-INTACT_IDLE",
        "SC-SeqV2-NO_IDLE",
        "SC-SeqV2-CONSOL_ONLY_NOWAVE",
        "SC-SeqV2-SHAM_IDLE"
    };
    std::vector<std::array<std::vector<RoundMetrics>, 3>> runs(names.size());

    for (uint64_t seed : seeds) {
        Rng r(seed);
        std::array<std::vector<uint32_t>, N_DOM> tr_a, tr_b;
        std::vector<uint32_t> a_test, b_test;
        for (uint32_t i = 0; i < ds.n; ++i) {
            int role = ds.labels[i];
            int dom = role / 3, sub = role % 3;
            if (sub == 0) { if (ds.is_train[i]) tr_a[dom].push_back(i); else a_test.push_back(i); }
            else if (sub == 1) { if (ds.is_train[i]) tr_b[dom].push_back(i); else b_test.push_back(i); }
        }
        for (int d = 0; d < N_DOM; ++d) {
            std::shuffle(tr_a[d].begin(), tr_a[d].end(), std::mt19937_64(r.next_u64()));
            std::shuffle(tr_b[d].begin(), tr_b[d].end(), std::mt19937_64(r.next_u64()));
        }

        // 1. Recency-kNN
        {
            RecencyKNN knn;
            uint64_t step = 0;
            for (int d = 0; d < N_DOM; ++d)
                for (int i = 0; i < 18; ++i) knn.add(&ds.img_zca[tr_b[d][i] * D_IN], r1_t[d], step++);
            runs[0][0].push_back(eval_round(ds, a_test, b_test, r1_t, [&](const float* x, float p[3]) { knn.predict_probs(x, p, step); }));
            for (int i = 0; i < 18; ++i) knn.add(&ds.img_zca[tr_b[1][i] * D_IN], r2_t[1], step++);
            runs[0][1].push_back(eval_round(ds, a_test, b_test, r2_t, [&](const float* x, float p[3]) { knn.predict_probs(x, p, step); }));
            for (int i = 0; i < 18; ++i) knn.add(&ds.img_zca[tr_b[0][i] * D_IN], r3_t[0], step++);
            runs[0][2].push_back(eval_round(ds, a_test, b_test, r3_t, [&](const float* x, float p[3]) { knn.predict_probs(x, p, step); }));
        }

        // 2. Online-Linear
        {
            OnlineLinear lin(0.15f);
            for (int d = 0; d < N_DOM; ++d)
                for (int i = 0; i < 18; ++i) lin.update(&ds.img_zca[tr_b[d][i] * D_IN], r1_t[d]);
            runs[1][0].push_back(eval_round(ds, a_test, b_test, r1_t, [&](const float* x, float p[3]) { lin.predict_probs(x, p); }));
            for (int i = 0; i < 18; ++i) lin.update(&ds.img_zca[tr_b[1][i] * D_IN], r2_t[1]);
            runs[1][1].push_back(eval_round(ds, a_test, b_test, r2_t, [&](const float* x, float p[3]) { lin.predict_probs(x, p); }));
            for (int i = 0; i < 18; ++i) lin.update(&ds.img_zca[tr_b[0][i] * D_IN], r3_t[0]);
            runs[1][2].push_back(eval_round(ds, a_test, b_test, r3_t, [&](const float* x, float p[3]) { lin.predict_probs(x, p); }));
        }

        // 3..6: SC-SeqV2 variants
        const std::array<SCMultiHopMedium::IdleMode, 4> imodes = {
            SCMultiHopMedium::IdleMode::INTACT,
            SCMultiHopMedium::IdleMode::NO_IDLE,
            SCMultiHopMedium::IdleMode::CONSOL_ONLY_NOWAVE,
            SCMultiHopMedium::IdleMode::SHAM_SCRAMBLED
        };
        for (int mi = 0; mi < 4; ++mi) {
            SCMultiHopMedium m;
            m.init(seed, w_pa, h_pa, k_rec);
            // Round 1: Teacher B->C + World A->B + Idle
            for (int i = 0; i < 18; ++i) {
                for (int d = 0; d < N_DOM; ++d) {
                    m.learn_bc(&ds.img_zca[tr_b[d][i] * D_IN], r1_t[d], true, pool);
                    m.learn_ab_transition(&ds.img_zca[tr_a[d][i] * D_IN], &ds.img_zca[tr_b[d][i] * D_IN], pool);
                }
            }
            m.run_idle(T_IDLE_DEFAULT, pool, imodes[mi]);
            runs[2 + mi][0].push_back(eval_round(ds, a_test, b_test, r1_t, [&](const float* x, float p[3]) {
                m.encode_input(x, pool, true, 1.80f); m.predict_probs(p);
            }));

            // Round 2: World reverses D2 (1 -> 0), TQ=0, Idle
            for (int i = 0; i < 18; ++i) {
                m.learn_bc(&ds.img_zca[tr_b[1][i] * D_IN], r2_t[1], false, pool);
            }
            m.run_idle(T_IDLE_DEFAULT, pool, imodes[mi]);
            runs[2 + mi][1].push_back(eval_round(ds, a_test, b_test, r2_t, [&](const float* x, float p[3]) {
                m.encode_input(x, pool, true, 1.80f); m.predict_probs(p);
            }));

            // Round 3: World reverses D1 (0 -> 1), TQ=0, Idle
            for (int i = 0; i < 18; ++i) {
                m.learn_bc(&ds.img_zca[tr_b[0][i] * D_IN], r3_t[0], false, pool);
            }
            m.run_idle(T_IDLE_DEFAULT, pool, imodes[mi]);
            runs[2 + mi][2].push_back(eval_round(ds, a_test, b_test, r3_t, [&](const float* x, float p[3]) {
                m.encode_input(x, pool, true, 1.80f); m.predict_probs(p);
            }));
        }
    }

    std::ofstream jfs(out_json);
    jfs << "{\n  \"n_pa\": " << (w_pa * h_pa) << ", \"rounds\": {\n";
    for (int ri = 0; ri < 3; ++ri) {
        std::cout << "\n=== ROUND " << (ri + 1) << " (N_pa=" << (w_pa * h_pa) << ", " << n_seeds << " seeds) ===\n";
        std::cout << std::left << std::setw(28) << "Model"
                  << std::right << std::setw(8) << "B_All"
                  << std::setw(8) << "A_D1"
                  << std::setw(8) << "A_D2"
                  << std::setw(8) << "A_D3"
                  << std::setw(8) << "A_All"
                  << std::setw(8) << "A_Bri" << "\n";
        std::cout << std::string(76, '-') << "\n";
        jfs << "    \"R" << (ri + 1) << "\": {\n";
        for (size_t mi = 0; mi < names.size(); ++mi) {
            double ba = 0, ad1 = 0, ad2 = 0, ad3 = 0, aa = 0, br = 0;
            for (const auto& m : runs[mi][ri]) {
                ba += m.b_all; ad1 += m.a_d[0]; ad2 += m.a_d[1]; ad3 += m.a_d[2];
                aa += m.a_all; br += m.a_brier;
            }
            double n = static_cast<double>(runs[mi][ri].size());
            std::cout << std::left << std::setw(28) << names[mi]
                      << std::right << std::fixed << std::setprecision(3)
                      << std::setw(8) << (ba / n)
                      << std::setw(8) << (ad1 / n)
                      << std::setw(8) << (ad2 / n)
                      << std::setw(8) << (ad3 / n)
                      << std::setw(8) << (aa / n)
                      << std::setw(8) << (br / n) << "\n";
            jfs << "      \"" << names[mi] << "\": {\"b_all\": " << (ba / n)
                << ", \"a_d1\": " << (ad1 / n) << ", \"a_d2\": " << (ad2 / n)
                << ", \"a_d3\": " << (ad3 / n) << ", \"a_all\": " << (aa / n)
                << ", \"a_brier\": " << (br / n) << "}";
            if (mi + 1 < names.size()) jfs << ",";
            jfs << "\n";
        }
        jfs << "    }";
        if (ri < 2) jfs << ",";
        jfs << "\n";
    }
    jfs << "  }\n}\n";
    return 0;
}
