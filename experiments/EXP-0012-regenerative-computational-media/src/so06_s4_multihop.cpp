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

struct BCTrial {
    uint32_t b_idx;
    int domain;
    int target;
    bool is_teacher;
};

struct ABTrial {
    uint32_t a_idx;
    uint32_t b_idx;
    int domain;
};

struct MultiHopMetrics {
    double b_d_acc[N_DOM]{};
    double b_overall = 0.0;
    double b_d2_false = 0.0;
    double a_d_acc[N_DOM]{};
    double a_overall = 0.0;
    double a_d2_false = 0.0;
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
    uint32_t W_PA = 64;
    uint32_t H_PA = 64;
    uint32_t N_PA = 4096;
    uint32_t K_REC = 256;
    float scale_n = 1.0f;
    float sqrt_scale = 1.0f;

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
    uint64_t idle_sensory_writes = 0;

    void init(uint64_t seed, uint32_t w_pa, uint32_t h_pa, uint32_t k_rec) {
        W_PA = w_pa;
        H_PA = h_pa;
        N_PA = w_pa * h_pa;
        K_REC = k_rec;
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
        idle_sensory_writes = 0;
    }

    void reset_fast_state() {
        u.assign(N_PA, 0.0f);
        a.assign(N_PA, 0.0f);
        x_stp.assign(N_PA, 1.0f);
        h_exc.assign(N_PA, 1.0f);
        e_pre.assign(N_PA, 0.0f);
        u_n.assign(N_PA, 0.0f);
        vals_buf.resize(N_PA);
        noise_buf.resize(N_PA);
    }

    void transplant_durable_from(const SCMultiHopMedium& src) {
        w_slow = src.w_slow;
        w_rec_cons = src.w_rec_cons;
        m_prot = src.m_prot;
        w_rec_fast.assign(N_PA * K_REC, 0.0f);
        w_fast.assign(N_DOM * N_PA, 0.0f);
        reset_fast_state();
    }

    void step_sheet(const float* x, PersistentPool& pool, float noise_std = 0.0f,
                    bool sham_scramble = false, bool zero_rec = false, float rec_gain_override = -1.0f) {
        float mean_a = 0.0f;
        for (uint32_t i = 0; i < N_PA; ++i) mean_a += a[i];
        mean_a /= static_cast<float>(N_PA);

        const float alpha_u = 0.45f;
        const float sens_gain = 1.60f;
        // Scale rec_gain gently so fan-in stays balanced across K_REC & N_PA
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
                    drive += 0.20f * h_exc[i] * h_exc[i] + (use_noise ? noise_buf[i] : 0.0f);
                }
                u_n[i] = (1.0f - alpha_u) * u[i] + alpha_u * drive;
                x_stp[i] = std::clamp(x_stp[i] + 0.05f * (1.0f - x_stp[i]) - 0.14f * sqrt_scale * a[i], 0.05f, 1.0f);
                if (x == nullptr) {
                    h_exc[i] = std::clamp(h_exc[i] + 0.010f * (1.0f - h_exc[i]) - 0.18f * sqrt_scale * a[i], 0.0f, 1.2f);
                }
            }
        });
        std::swap(u, u_n);

        // 5% k-WTA sparsity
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
            u.assign(N_PA, 0.0f);
            a.assign(N_PA, 0.0f);
            x_stp.assign(N_PA, 1.0f);
            e_pre.assign(N_PA, 0.0f);
        }
        for (uint32_t t = 0; t < T_STIM; ++t) {
            step_sheet(x, pool, 0.0f, false, false, rec_g);
        }
    }

    void learn_ab_transition(const float* x_a, const float* x_b, PersistentPool& pool, bool freeze_plast = false) {
        encode_input(x_a, pool, true, 0.0f);
        std::vector<float> a_src = a;
        encode_input(x_b, pool, false, 0.0f);
        if (freeze_plast) return;

        const float dw_scale = 10.0f * scale_n;
        pool.parallel_for(N_PA, [&](uint32_t lo, uint32_t hi, uint32_t) {
            for (uint32_t i = lo; i < hi; ++i) {
                if (a[i] <= 1e-4f) continue;
                const uint32_t* rsrc = &rec_src[i * K_REC];
                float* rwf = &w_rec_fast[i * K_REC];
                float* rwc = &w_rec_cons[i * K_REC];
                for (uint32_t k = 0; k < K_REC; ++k) {
                    uint32_t j = rsrc[k];
                    float dw = dw_scale * a[i] * a_src[j];
                    rwf[k] = std::clamp(rwf[k] + dw, 0.0f, 0.45f);
                    rwc[k] = std::clamp(rwc[k] + 0.10f * dw, 0.0f, 0.45f);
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

    void learn_bc(const float* x_b, int target, bool is_teacher,
                  PersistentPool& pool, bool freeze_plast = false) {
        encode_input(x_b, pool, true, 0.0f);
        if (freeze_plast) return;

        float probs[3];
        predict_probs(probs);

        float err[3];
        for (int c = 0; c < N_DOM; ++c) {
            float y = (c == target) ? 1.0f : 0.0f;
            err[c] = y - probs[c];
        }

        const float eta_f = is_teacher ? 0.65f : 0.90f;
        const float eta_s = is_teacher ? 0.22f : 0.22f;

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
                    mp[i] *= 0.80f;
                } else {
                    ws[i] += eta_s * prot_factor * ec * ai;
                    if (confirmed) mp[i] = std::min(1.0f, mp[i] + 0.60f * ai * 5.0f * sqrt_scale);
                }
                ws[i] = std::clamp(ws[i], -1.5f, 1.5f);
            }
        }
    }

    enum class IdleMode { INTACT = 0, NO_IDLE, ELAPSED_PASSIVE, CONSOL_ONLY_NO_WAVE, SHAM_SCRAMBLED };

    void run_idle(uint32_t steps, PersistentPool& pool, IdleMode imode, bool freeze_plast = false) {
        if (imode != IdleMode::NO_IDLE && steps > 0) {
            u.assign(N_PA, 0.0f);
            a.assign(N_PA, 0.0f);
            x_stp.assign(N_PA, 1.0f);
            h_exc.assign(N_PA, 1.0f);
            e_pre.assign(N_PA, 0.0f);
            bool sham = (imode == IdleMode::SHAM_SCRAMBLED);
            bool zero_rec = (imode == IdleMode::ELAPSED_PASSIVE || imode == IdleMode::CONSOL_ONLY_NO_WAVE);
            const float act_th = 0.04f / sqrt_scale;
            const float cons_lr = 14.0f * scale_n;

            for (uint32_t t = 0; t < steps; ++t) {
                step_sheet(nullptr, pool, 0.06f, sham, zero_rec);
                if (!freeze_plast && imode != IdleMode::ELAPSED_PASSIVE && (t % 5 == 4)) {
                    if (imode == IdleMode::CONSOL_ONLY_NO_WAVE) {
                        float mean_a = 0.0f;
                        for (uint32_t i = 0; i < N_PA; ++i) mean_a += a[i];
                        mean_a /= static_cast<float>(N_PA);
                        pool.parallel_for(N_PA, [&](uint32_t lo, uint32_t hi, uint32_t) {
                            for (uint32_t i = lo; i < hi; ++i) {
                                const float* rwf = &w_rec_fast[i * K_REC];
                                float* rwc = &w_rec_cons[i * K_REC];
                                for (uint32_t k = 0; k < K_REC; ++k) {
                                    float dw = 0.08f * mean_a * sqrt_scale * (rwf[k] - 0.10f * rwc[k]);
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
                                    float dw = cons_lr * a[i] * e_pre[j] * (rwf[k] - 0.05f * rwc[k]);
                                    rwc[k] = std::clamp(rwc[k] + dw, 0.0f, 0.45f);
                                }
                            }
                        });
                    }
                }
            }
        }
        for (float& v : w_fast) v *= 0.15f;
        for (float& v : w_rec_fast) v *= 0.05f;
    }
};

struct PassiveKNN {
    struct Entry { std::vector<float> x; int target; uint64_t step; };
    std::vector<Entry> mem;
    int k = 7;
    float recency_decay = 1.0f;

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
            float rw = (recency_decay >= 0.9999f) ? 1.0f : std::pow(recency_decay, age);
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
    float l2 = 0.0f;

    OnlineLinear(float learning_rate, float l2_reg = 0.0f)
        : w(N_DOM * D_IN, 0.0f), lr(learning_rate), l2(l2_reg) {}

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
        float probs[3];
        predict_probs(x, probs);
        for (int c = 0; c < N_DOM; ++c) {
            float err = ((c == target) ? 1.0f : 0.0f) - probs[c];
            float* wc = &w[c * D_IN];
            for (int d = 0; d < D_IN; ++d) {
                wc[d] = wc[d] * (1.0f - lr * l2) + lr * err * x[d];
            }
            b[c] += lr * err;
        }
    }
};

struct OnlineMLP {
    static constexpr int H = 128;
    std::vector<float> w1, b1, w2;
    float b2[3]{};
    float lr = 0.12f;
    float l2 = 0.0f;

    void init(uint64_t seed, float learning_rate, float l2_reg = 0.0f) {
        lr = learning_rate; l2 = l2_reg;
        Rng r(seed);
        w1.resize(H * D_IN); b1.assign(H, 0.0f); w2.resize(N_DOM * H);
        float s1 = std::sqrt(2.0f / D_IN), s2 = std::sqrt(2.0f / H);
        for (float& v : w1) v = r.normal_f() * s1;
        for (float& v : w2) v = r.normal_f() * s2;
        b2[0] = b2[1] = b2[2] = 0.0f;
    }

    void forward(const float* x, std::vector<float>& h, float probs[3]) const {
        h.resize(H);
        for (int j = 0; j < H; ++j) {
            float acc = b1[j];
            const float* wj = &w1[j * D_IN];
            for (int d = 0; d < D_IN; ++d) acc += wj[d] * x[d];
            h[j] = (acc > 0.0f) ? acc : 0.0f;
        }
        float logits[3];
        for (int c = 0; c < N_DOM; ++c) {
            float acc = b2[c];
            const float* wc = &w2[c * H];
            for (int j = 0; j < H; ++j) acc += wc[j] * h[j];
            logits[c] = acc;
        }
        softmax3(logits, probs);
    }

    void update(const float* x, int target) {
        std::vector<float> h; float probs[3];
        forward(x, h, probs);
        float err2[3];
        for (int c = 0; c < N_DOM; ++c) err2[c] = ((c == target) ? 1.0f : 0.0f) - probs[c];
        std::vector<float> dh(H, 0.0f);
        for (int c = 0; c < N_DOM; ++c) {
            float* wc = &w2[c * H];
            for (int j = 0; j < H; ++j) {
                dh[j] += err2[c] * wc[j];
                wc[j] = wc[j] * (1.0f - lr * l2) + lr * err2[c] * h[j];
            }
            b2[c] += lr * err2[c];
        }
        for (int j = 0; j < H; ++j) {
            if (h[j] <= 0.0f) continue;
            float* wj = &w1[j * D_IN];
            float g = lr * dh[j];
            for (int d = 0; d < D_IN; ++d) wj[d] = wj[d] * (1.0f - lr * l2) + g * x[d];
            b1[j] += g;
        }
    }
};

enum class TeacherMode { MANIPULATED_CONTROL = 0, QWEN3_UNFILTERED = 1 };

void build_multihop_streams(const Dataset& ds, uint64_t seed, TeacherMode tmode,
                            std::vector<ABTrial>& ab_trials,
                            std::vector<BCTrial>& p1_bc,
                            std::vector<BCTrial>& p2_bc,
                            std::vector<uint32_t>& a_test,
                            std::vector<uint32_t>& b_test) {
    Rng r(seed);
    std::array<std::vector<uint32_t>, N_DOM> tr_a, tr_b;
    a_test.clear(); b_test.clear();
    for (uint32_t i = 0; i < ds.n; ++i) {
        int role = ds.labels[i];
        int dom = role / 3;
        int sub = role % 3;
        if (sub == 0) {
            if (ds.is_train[i]) tr_a[dom].push_back(i);
            else a_test.push_back(i);
        } else if (sub == 1) {
            if (ds.is_train[i]) tr_b[dom].push_back(i);
            else b_test.push_back(i);
        }
    }
    for (int d = 0; d < N_DOM; ++d) {
        std::shuffle(tr_a[d].begin(), tr_a[d].end(), std::mt19937_64(r.next_u64()));
        std::shuffle(tr_b[d].begin(), tr_b[d].end(), std::mt19937_64(r.next_u64()));
    }

    ab_trials.clear();
    p1_bc.clear();
    p2_bc.clear();

    for (int d = 0; d < N_DOM; ++d) {
        for (int i = 0; i < 18; ++i) {
            ab_trials.push_back({tr_a[d][i], tr_b[d][i], d});
        }
    }
    std::shuffle(ab_trials.begin(), ab_trials.end(), std::mt19937_64(r.next_u64()));

    for (int i = 0; i < 18; ++i) {
        int t0 = (tmode == TeacherMode::QWEN3_UNFILTERED) ? ds.qwen_pred[tr_b[0][i]] : 0;
        int t1 = (tmode == TeacherMode::QWEN3_UNFILTERED) ? ds.qwen_pred[tr_b[1][i]] : 0;
        p1_bc.push_back({tr_b[0][i], 0, t0, true});
        p1_bc.push_back({tr_b[1][i], 1, t1, true});
        if (tmode == TeacherMode::QWEN3_UNFILTERED) {
            p1_bc.push_back({tr_b[2][i], 2, ds.qwen_pred[tr_b[2][i]], true});
        }
    }
    for (int i = 0; i < 2; ++i) p1_bc.push_back({tr_b[0][i], 0, 0, false});
    if (tmode == TeacherMode::MANIPULATED_CONTROL) {
        for (int i = 0; i < 12; ++i) p1_bc.push_back({tr_b[2][i], 2, 2, false});
    }
    std::shuffle(p1_bc.begin(), p1_bc.end(), std::mt19937_64(r.next_u64()));

    for (int i = 0; i < 18; ++i) {
        p2_bc.push_back({tr_b[1][i], 1, 1, false});
        if (tmode == TeacherMode::QWEN3_UNFILTERED) {
            p2_bc.push_back({tr_b[2][i], 2, 2, false});
        }
    }
    std::shuffle(p2_bc.begin(), p2_bc.end(), std::mt19937_64(r.next_u64()));
}

template <typename PredictFn>
MultiHopMetrics evaluate_multihop(const Dataset& ds,
                                  const std::vector<uint32_t>& a_test,
                                  const std::vector<uint32_t>& b_test,
                                  PredictFn&& pred_fn) {
    MultiHopMetrics m;
    int b_ok[N_DOM]{}, b_n[N_DOM]{}, b_d2f = 0;
    for (uint32_t idx : b_test) {
        int dom = ds.labels[idx] / 3;
        float probs[3]; pred_fn(&ds.img_zca[idx * D_IN], probs);
        int pred = argmax3(probs);
        b_n[dom]++;
        if (pred == dom) b_ok[dom]++;
        if (dom == 1 && pred == 0) b_d2f++;
    }
    for (int d = 0; d < N_DOM; ++d) m.b_d_acc[d] = static_cast<double>(b_ok[d]) / std::max(1, b_n[d]);
    m.b_overall = (m.b_d_acc[0] + m.b_d_acc[1] + m.b_d_acc[2]) / 3.0;
    m.b_d2_false = static_cast<double>(b_d2f) / std::max(1, b_n[1]);

    int a_ok[N_DOM]{}, a_n[N_DOM]{}, a_d2f = 0;
    double brier = 0.0;
    for (uint32_t idx : a_test) {
        int dom = ds.labels[idx] / 3;
        float probs[3]; pred_fn(&ds.img_zca[idx * D_IN], probs);
        int pred = argmax3(probs);
        a_n[dom]++;
        if (pred == dom) a_ok[dom]++;
        if (dom == 1 && pred == 0) a_d2f++;
        for (int c = 0; c < N_DOM; ++c) {
            float diff = probs[c] - ((c == dom) ? 1.0f : 0.0f);
            brier += static_cast<double>(diff * diff);
        }
    }
    for (int d = 0; d < N_DOM; ++d) m.a_d_acc[d] = static_cast<double>(a_ok[d]) / std::max(1, a_n[d]);
    m.a_overall = (m.a_d_acc[0] + m.a_d_acc[1] + m.a_d_acc[2]) / 3.0;
    m.a_d2_false = static_cast<double>(a_d2f) / std::max(1, a_n[1]);
    m.a_brier = brier / std::max<size_t>(1, a_test.size());
    return m;
}

} // namespace

int main(int argc, char** argv) {
    uint32_t w_pa = 64;
    uint32_t h_pa = 64;
    uint32_t k_rec = 256;
    uint32_t n_threads = 0;
    std::string data_path = "/tmp/so06_s4/s4_clip_dataset.bin";
    std::string out_json = "/tmp/so06_s4/multihop_results.json";

    for (int i = 1; i + 1 < argc; i += 2) {
        std::string k = argv[i];
        std::string v = argv[i + 1];
        if (k == "--w-pa") w_pa = static_cast<uint32_t>(std::stoul(v));
        else if (k == "--h-pa") h_pa = static_cast<uint32_t>(std::stoul(v));
        else if (k == "--k-rec") k_rec = static_cast<uint32_t>(std::stoul(v));
        else if (k == "--threads") n_threads = static_cast<uint32_t>(std::stoul(v));
        else if (k == "--data-path") data_path = v;
        else if (k == "--out-json") out_json = v;
    }

    Dataset ds;
    if (!ds.load(data_path)) {
        std::cerr << "Failed to load " << data_path << "\n";
        return 1;
    }

    PersistentPool pool(n_threads, true);
    const std::array<uint64_t, 4> seeds = {6001, 6002, 6003, 6004};
    const std::array<std::pair<TeacherMode, std::string>, 2> modes = {{
        {TeacherMode::MANIPULATED_CONTROL, "M1_MANIPULATED_CONTROL"},
        {TeacherMode::QWEN3_UNFILTERED, "M2_QWEN3_UNFILTERED"}
    }};

    std::ofstream jfs(out_json);
    jfs << "{\n  \"n_pa\": " << (w_pa * h_pa)
        << ", \"w_pa\": " << w_pa << ", \"h_pa\": " << h_pa
        << ", \"k_rec\": " << k_rec << ", \"threads\": " << pool.num_threads()
        << ",\n  \"modes\": {\n";

    for (size_t mi = 0; mi < modes.size(); ++mi) {
        const auto& [tmode, mode_name] = modes[mi];
        std::vector<std::string> names = {
            "Passive-kNN(k=7)",
            "Recency-kNN(dec=0.85)",
            "Online-Linear(lr=0.02)",
            "Online-Linear(lr=0.15)",
            "Online-MLP(lr=0.02)",
            "Online-MLP(lr=0.12)",
            "SC-2Hop-INTACT_IDLE",
            "SC-2Hop-NO_IDLE",
            "SC-2Hop-ELAPSED_PASSIVE",
            "SC-2Hop-CONSOL_ONLY_NOWAVE",
            "SC-2Hop-SHAM_IDLE",
            "SC-2Hop-FREEZE_PLAST",
            "SC-2Hop-WEIGHT_TRANSPLANT"
        };
        std::vector<std::vector<MultiHopMetrics>> all_runs(names.size());

        for (uint64_t seed : seeds) {
            std::vector<ABTrial> ab;
            std::vector<BCTrial> p1, p2;
            std::vector<uint32_t> a_test, b_test;
            build_multihop_streams(ds, seed, tmode, ab, p1, p2, a_test, b_test);

            for (int idx_m = 0; idx_m < 2; ++idx_m) {
                PassiveKNN knn;
                knn.recency_decay = (idx_m == 0) ? 1.0f : 0.85f;
                uint64_t step = 0;
                for (const auto& tr : p1) knn.add(&ds.img_zca[tr.b_idx * D_IN], tr.target, step++);
                for (const auto& tr : p2) knn.add(&ds.img_zca[tr.b_idx * D_IN], tr.target, step++);
                all_runs[idx_m].push_back(evaluate_multihop(ds, a_test, b_test, [&](const float* x, float p[3]) {
                    knn.predict_probs(x, p, step);
                }));
            }

            for (int idx_m = 0; idx_m < 2; ++idx_m) {
                OnlineLinear lin(idx_m == 0 ? 0.02f : 0.15f, idx_m == 0 ? 1e-3f : 0.0f);
                for (const auto& tr : p1) lin.update(&ds.img_zca[tr.b_idx * D_IN], tr.target);
                for (const auto& tr : p2) lin.update(&ds.img_zca[tr.b_idx * D_IN], tr.target);
                all_runs[2 + idx_m].push_back(evaluate_multihop(ds, a_test, b_test, [&](const float* x, float p[3]) {
                    lin.predict_probs(x, p);
                }));
            }

            for (int idx_m = 0; idx_m < 2; ++idx_m) {
                OnlineMLP mlp; mlp.init(seed, idx_m == 0 ? 0.02f : 0.12f, idx_m == 0 ? 1e-3f : 0.0f);
                for (const auto& tr : p1) mlp.update(&ds.img_zca[tr.b_idx * D_IN], tr.target);
                for (const auto& tr : p2) mlp.update(&ds.img_zca[tr.b_idx * D_IN], tr.target);
                all_runs[4 + idx_m].push_back(evaluate_multihop(ds, a_test, b_test, [&](const float* x, float p[3]) {
                    std::vector<float> h; mlp.forward(x, h, p);
                }));
            }

            SCMultiHopMedium base;
            base.init(seed, w_pa, h_pa, k_rec);
            for (const auto& tr : p1) {
                base.learn_bc(&ds.img_zca[tr.b_idx * D_IN], tr.target, tr.is_teacher, pool);
            }
            for (const auto& tr : ab) {
                base.learn_ab_transition(&ds.img_zca[tr.a_idx * D_IN], &ds.img_zca[tr.b_idx * D_IN], pool);
            }
            SCMultiHopMedium m_freeze = base;
            for (const auto& tr : p2) {
                base.learn_bc(&ds.img_zca[tr.b_idx * D_IN], tr.target, false, pool);
                m_freeze.learn_bc(&ds.img_zca[tr.b_idx * D_IN], tr.target, false, pool, true);
            }

            {
                SCMultiHopMedium m = base;
                m.run_idle(T_IDLE_DEFAULT, pool, SCMultiHopMedium::IdleMode::INTACT, false);
                all_runs[6].push_back(evaluate_multihop(ds, a_test, b_test, [&](const float* x, float p[3]) {
                    m.encode_input(x, pool, true, 1.80f); m.predict_probs(p);
                }));
                SCMultiHopMedium tr_m; tr_m.init(seed, w_pa, h_pa, k_rec);
                tr_m.transplant_durable_from(m);
                all_runs[12].push_back(evaluate_multihop(ds, a_test, b_test, [&](const float* x, float p[3]) {
                    tr_m.encode_input(x, pool, true, 1.80f); tr_m.predict_probs(p);
                }));
            }
            {
                SCMultiHopMedium m = base;
                m.run_idle(0, pool, SCMultiHopMedium::IdleMode::NO_IDLE, false);
                all_runs[7].push_back(evaluate_multihop(ds, a_test, b_test, [&](const float* x, float p[3]) {
                    m.encode_input(x, pool, true, 1.80f); m.predict_probs(p);
                }));
            }
            {
                SCMultiHopMedium m = base;
                m.run_idle(T_IDLE_DEFAULT, pool, SCMultiHopMedium::IdleMode::ELAPSED_PASSIVE, false);
                all_runs[8].push_back(evaluate_multihop(ds, a_test, b_test, [&](const float* x, float p[3]) {
                    m.encode_input(x, pool, true, 1.80f); m.predict_probs(p);
                }));
            }
            {
                SCMultiHopMedium m = base;
                m.run_idle(T_IDLE_DEFAULT, pool, SCMultiHopMedium::IdleMode::CONSOL_ONLY_NO_WAVE, false);
                all_runs[9].push_back(evaluate_multihop(ds, a_test, b_test, [&](const float* x, float p[3]) {
                    m.encode_input(x, pool, true, 1.80f); m.predict_probs(p);
                }));
            }
            {
                SCMultiHopMedium m = base;
                m.run_idle(T_IDLE_DEFAULT, pool, SCMultiHopMedium::IdleMode::SHAM_SCRAMBLED, false);
                all_runs[10].push_back(evaluate_multihop(ds, a_test, b_test, [&](const float* x, float p[3]) {
                    m.encode_input(x, pool, true, 1.80f); m.predict_probs(p);
                }));
            }
            {
                m_freeze.run_idle(T_IDLE_DEFAULT, pool, SCMultiHopMedium::IdleMode::INTACT, true);
                all_runs[11].push_back(evaluate_multihop(ds, a_test, b_test, [&](const float* x, float p[3]) {
                    m_freeze.encode_input(x, pool, true, 1.80f); m_freeze.predict_probs(p);
                }));
            }
        }

        std::cout << "\n=== " << mode_name << " N_pa=" << (w_pa * h_pa)
                  << " K_rec=" << k_rec << " (4 seeds: 6001..6004, N_B=36, N_A=36) ===\n";
        std::cout << std::left << std::setw(28) << "Model"
                  << std::right << std::setw(8) << "B_All"
                  << std::setw(8) << "B_D2"
                  << std::setw(8) << "A_D1"
                  << std::setw(8) << "A_D2"
                  << std::setw(8) << "A_D3"
                  << std::setw(8) << "A_All"
                  << std::setw(8) << "A_D2F"
                  << std::setw(8) << "A_Bri"
                  << "\n";
        std::cout << std::string(92, '-') << "\n";

        jfs << "    \"" << mode_name << "\": {\n";
        for (size_t i = 0; i < names.size(); ++i) {
            double ba = 0, bd2 = 0, ad1 = 0, ad2 = 0, ad3 = 0, aa = 0, ad2f = 0, abr = 0;
            for (const auto& m : all_runs[i]) {
                ba += m.b_overall; bd2 += m.b_d_acc[1];
                ad1 += m.a_d_acc[0]; ad2 += m.a_d_acc[1]; ad3 += m.a_d_acc[2];
                aa += m.a_overall; ad2f += m.a_d2_false; abr += m.a_brier;
            }
            double n = static_cast<double>(all_runs[i].size());
            std::cout << std::left << std::setw(28) << names[i]
                      << std::right << std::fixed << std::setprecision(3)
                      << std::setw(8) << (ba / n)
                      << std::setw(8) << (bd2 / n)
                      << std::setw(8) << (ad1 / n)
                      << std::setw(8) << (ad2 / n)
                      << std::setw(8) << (ad3 / n)
                      << std::setw(8) << (aa / n)
                      << std::setw(8) << (ad2f / n)
                      << std::setw(8) << (abr / n)
                      << "\n";
            jfs << "      \"" << names[i] << "\": {"
                << "\"b_all\": " << (ba / n) << ", \"b_d2\": " << (bd2 / n)
                << ", \"a_d1\": " << (ad1 / n) << ", \"a_d2\": " << (ad2 / n)
                << ", \"a_d3\": " << (ad3 / n) << ", \"a_all\": " << (aa / n)
                << ", \"a_d2f\": " << (ad2f / n) << ", \"a_brier\": " << (abr / n)
                << ", \"per_seed\": [";
            for (size_t si = 0; si < seeds.size(); ++si) {
                const auto& m = all_runs[i][si];
                jfs << "{\"seed\": " << seeds[si]
                    << ", \"b_all\": " << m.b_overall
                    << ", \"b_d2\": " << m.b_d_acc[1]
                    << ", \"a_d1\": " << m.a_d_acc[0]
                    << ", \"a_d2\": " << m.a_d_acc[1]
                    << ", \"a_d3\": " << m.a_d_acc[2]
                    << ", \"a_all\": " << m.a_overall
                    << ", \"a_d2f\": " << m.a_d2_false
                    << ", \"a_brier\": " << m.a_brier << "}";
                if (si + 1 < seeds.size()) jfs << ", ";
            }
            jfs << "]}";
            if (i + 1 < names.size()) jfs << ",";
            jfs << "\n";
        }
        jfs << "    }";
        if (mi + 1 < modes.size()) jfs << ",";
        jfs << "\n";
    }
    jfs << "  }\n}\n";
    return 0;
}
