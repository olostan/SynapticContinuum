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
constexpr uint32_t W_PA = 64;
constexpr uint32_t H_PA = 64;
constexpr uint32_t N_PA = W_PA * H_PA;
constexpr uint32_t K_SENS = 24;
constexpr uint32_t K_REC = 256;
constexpr uint32_t T_STIM = 10;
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
    // 1-hop B_test -> C
    double b_d_acc[N_DOM]{};
    double b_overall = 0.0;
    double b_d2_false = 0.0;
    // 2-hop unseen A_test -> C (NEVER paired with C in training!)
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
    std::vector<uint16_t> sens_idx;
    std::vector<float>    sens_sgn;
    std::vector<uint32_t> rec_src;

    std::vector<float> u, a, x_stp, tag, e_pre, fat;
    std::vector<float> u_n;
    std::vector<float> vals_buf, noise_buf;

    std::vector<float> w_rec;
    std::vector<float> w_fast;
    std::vector<float> w_slow;
    std::vector<float> m_prot;

    Rng rng;
    uint64_t idle_sensory_writes = 0;

    void init(uint64_t seed) {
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
        w_rec.assign(N_PA * K_REC, 0.001f);
        w_fast.assign(N_DOM * N_PA, 0.0f);
        w_slow.assign(N_DOM * N_PA, 0.0f);
        m_prot.assign(N_DOM * N_PA, 0.0f);
        idle_sensory_writes = 0;
    }

    void reset_fast_state() {
        u.assign(N_PA, 0.0f);
        a.assign(N_PA, 0.0f);
        x_stp.assign(N_PA, 1.0f);
        tag.assign(N_PA, 0.0f);
        e_pre.assign(N_PA, 0.0f);
        fat.assign(N_PA, 0.0f);
        u_n.assign(N_PA, 0.0f);
        vals_buf.resize(N_PA);
        noise_buf.resize(N_PA);
    }

    void transplant_durable_from(const SCMultiHopMedium& src) {
        w_slow = src.w_slow;
        w_rec = src.w_rec;
        m_prot = src.m_prot;
        w_fast.assign(N_DOM * N_PA, 0.0f);
        reset_fast_state();
    }

    void step_sheet(const float* x, PersistentPool& pool, float noise_std = 0.0f,
                    bool sham_scramble = false, bool zero_rec = false) {
        float mean_a = 0.0f;
        for (uint32_t i = 0; i < N_PA; ++i) mean_a += a[i];
        mean_a /= static_cast<float>(N_PA);

        const float alpha_u = 0.45f;
        const float sens_gain = 1.60f;
        const float rec_gain = (x == nullptr) ? 2.50f : 0.25f;
        const float g_inh = 2.40f;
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
                    const float* rw = &w_rec[i * K_REC];
                    if (!sham_scramble) {
                        for (uint32_t k = 0; k < K_REC; ++k) {
                            uint32_t j = rsrc[k];
                            r_in += rw[k] * a[j] * x_stp[j];
                        }
                    } else {
                        for (uint32_t k = 0; k < K_REC; ++k) {
                            uint32_t j = (rsrc[k] + 137u * k + 17u) % N_PA;
                            r_in += rw[k] * a[j] * x_stp[j];
                        }
                    }
                }
                float drive = s_in + rec_gain * r_in - g_inh * mean_a;
                if (x == nullptr) {
                    drive += 2.50f * tag[i] - 2.00f * fat[i] + (use_noise ? noise_buf[i] : 0.0f);
                }
                u_n[i] = (1.0f - alpha_u) * u[i] + alpha_u * drive;
                x_stp[i] = std::clamp(x_stp[i] + 0.06f * (1.0f - x_stp[i]) - 0.16f * a[i], 0.05f, 1.0f);
                if (x == nullptr) {
                    fat[i] = std::clamp(0.985f * fat[i] + 0.45f * a[i], 0.0f, 2.0f);
                }
            }
        });
        std::swap(u, u_n);

        // 5% k-WTA sparsity
        std::copy(u.begin(), u.end(), vals_buf.begin());
        const uint32_t k_win = N_PA * 5 / 100;
        std::nth_element(vals_buf.begin(), vals_buf.end() - k_win, vals_buf.end());
        float min_th = (x == nullptr) ? 0.06f : 0.05f;
        float th = std::max(min_th, *(vals_buf.end() - k_win));

        float norm2 = 0.0f;
        for (uint32_t i = 0; i < N_PA; ++i) {
            float act = (u[i] > th) ? (u[i] - th) : 0.0f;
            a[i] = act;
            norm2 += act * act;
        }
        float inv_norm = 1.0f / std::sqrt(std::max(1e-6f, norm2));
        for (uint32_t i = 0; i < N_PA; ++i) {
            a[i] *= inv_norm;
            e_pre[i] = 0.86f * e_pre[i] + a[i];
        }
    }

    void encode_input(const float* x, PersistentPool& pool, bool reset_u = true) {
        if (reset_u) {
            u.assign(N_PA, 0.0f);
            a.assign(N_PA, 0.0f);
            x_stp.assign(N_PA, 1.0f);
            e_pre.assign(N_PA, 0.0f);
        }
        for (uint32_t t = 0; t < T_STIM; ++t) {
            step_sheet(x, pool, 0.0f, false, false);
        }
    }

    // World A -> B transition episode: teaches asymmetric w_rec (A -> B)
    void learn_ab_transition(const float* x_a, const float* x_b, PersistentPool& pool, bool freeze_plast = false) {
        encode_input(x_a, pool, true);
        std::vector<float> a_src = a;
        if (!freeze_plast) {
            for (uint32_t i = 0; i < N_PA; ++i) {
                tag[i] = 0.992f * tag[i] + 0.35f * a_src[i];
            }
        }
        // Present B immediately following A (continuous stream)
        encode_input(x_b, pool, false);
        if (freeze_plast) return;

        pool.parallel_for(N_PA, [&](uint32_t lo, uint32_t hi, uint32_t) {
            for (uint32_t i = lo; i < hi; ++i) {
                if (a[i] <= 1e-4f) continue;
                const uint32_t* rsrc = &rec_src[i * K_REC];
                float* rw = &w_rec[i * K_REC];
                for (uint32_t k = 0; k < K_REC; ++k) {
                    uint32_t j = rsrc[k];
                    float dw = 12.0f * a[i] * (a_src[j] - 0.10f * rw[k]);
                    rw[k] = std::clamp(rw[k] + dw, 0.0f, 0.40f);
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
        encode_input(x_b, pool, true);
        if (freeze_plast) return;

        float probs[3];
        predict_probs(probs);

        float err[3];
        float abs_err = 0.0f;
        for (int c = 0; c < N_DOM; ++c) {
            float y = (c == target) ? 1.0f : 0.0f;
            err[c] = y - probs[c];
            abs_err += std::abs(err[c]);
        }
        float surprise = 0.5f * abs_err;
        (void)surprise;
        // Keep tag focused on A-originating transitions rather than B2 hogging idle nucleation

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
                    if (confirmed) mp[i] = std::min(1.0f, mp[i] + 0.60f * ai * 5.0f);
                }
                ws[i] = std::clamp(ws[i], -1.5f, 1.5f);
            }
        }
    }

    // Endogenous silent idle: spontaneous A waves -> w_rec propagates A->B -> B activates C ->
    // 2-hop eligibility e_pre consolidates A -> C into durable w_slow!
    enum class IdleMode { INTACT = 0, NO_IDLE, ELAPSED_PASSIVE, SHAM_SCRAMBLED };

    void run_idle(uint32_t steps, PersistentPool& pool, IdleMode imode, bool freeze_plast = false) {
        if (imode != IdleMode::NO_IDLE && steps > 0) {
            u.assign(N_PA, 0.0f);
            a.assign(N_PA, 0.0f);
            x_stp.assign(N_PA, 1.0f);
            e_pre.assign(N_PA, 0.0f);
            fat.assign(N_PA, 0.0f);
            bool sham = (imode == IdleMode::SHAM_SCRAMBLED);
            bool zero_rec = (imode == IdleMode::ELAPSED_PASSIVE);

            std::vector<float> e_delayed(N_PA, 0.0f);
            for (uint32_t t = 0; t < steps; ++t) {
                if (t % 25 == 0) {
                    // Fresh spontaneous nucleation window (keep fat[] so assemblies take turns!)
                    u.assign(N_PA, 0.0f);
                    a.assign(N_PA, 0.0f);
                    e_pre.assign(N_PA, 0.0f);
                    e_delayed.assign(N_PA, 0.0f);
                }
                if (t % 25 == 6) e_delayed = e_pre;
                step_sheet(nullptr, pool, 0.04f, sham, zero_rec);

                if (!freeze_plast && !zero_rec && (t % 25 >= 10) && (t % 5 == 0)) {
                    float probs[3];
                    predict_probs(probs);
                    int win_c = argmax3(probs);
                    if (probs[win_c] > 0.72f) {
                        float* ws = &w_slow[win_c * N_PA];
                        float* mp = &m_prot[win_c * N_PA];
                        float conf = probs[win_c] - 0.50f;
                        for (uint32_t i = 0; i < N_PA; ++i) {
                            if (e_delayed[i] <= 0.05f) continue;
                            float prot_factor = 1.0f - 0.85f * mp[i];
                            ws[i] = std::clamp(ws[i] + 0.12f * prot_factor * conf * e_delayed[i], -1.5f, 1.5f);
                        }
                    }
                }
            }
        }
        for (float& v : w_fast) v *= 0.15f;
    }
};

// Baselines (1-hop, with stronger small-LR/L2 and recency-weighted kNN)
struct PassiveKNN {
    struct Entry { std::vector<float> x; int target; uint64_t step; };
    std::vector<Entry> mem;
    int k = 7;
    float recency_decay = 1.0f; // 1.0 = unweighted passive; <1.0 = recency-weighted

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

void build_multihop_streams(const Dataset& ds, uint64_t seed,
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

    // World A -> B transitions (18 pairs per domain)
    for (int d = 0; d < N_DOM; ++d) {
        for (int i = 0; i < 18; ++i) {
            ab_trials.push_back({tr_a[d][i], tr_b[d][i], d});
        }
    }
    std::shuffle(ab_trials.begin(), ab_trials.end(), std::mt19937_64(r.next_u64()));

    // Phase 1 B -> C:
    //   D1: 18 teacher (correct=0) + 2 world
    //   D2: 18 teacher (confidently false=0) + 0 world
    //   D3: 0 teacher + 12 world (untaught)
    for (int i = 0; i < 18; ++i) {
        p1_bc.push_back({tr_b[0][i], 0, 0, true});
        p1_bc.push_back({tr_b[1][i], 1, 0, true});
    }
    for (int i = 0; i < 2; ++i) p1_bc.push_back({tr_b[0][i], 0, 0, false});
    for (int i = 0; i < 12; ++i) p1_bc.push_back({tr_b[2][i], 2, 2, false});
    std::shuffle(p1_bc.begin(), p1_bc.end(), std::mt19937_64(r.next_u64()));

    // Phase 2 B -> C (teacher_queries == 0): 18 direct world counterevidence for D2 -> 1
    for (int i = 0; i < 18; ++i) p2_bc.push_back({tr_b[1][i], 1, 1, false});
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

int main() {
    Dataset ds;
    if (!ds.load("/tmp/so06_s4/s4_clip_dataset.bin")) {
        std::cerr << "Failed to load /tmp/so06_s4/s4_clip_dataset.bin\n";
        return 1;
    }

    PersistentPool pool(0, true);
    const std::array<uint64_t, 4> seeds = {6001, 6002, 6003, 6004};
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
        "SC-2Hop-SHAM_IDLE",
        "SC-2Hop-FREEZE_PLAST",
        "SC-2Hop-WEIGHT_TRANSPLANT"
    };
    std::vector<std::vector<MultiHopMetrics>> all_runs(names.size());

    for (uint64_t seed : seeds) {
        std::vector<ABTrial> ab;
        std::vector<BCTrial> p1, p2;
        std::vector<uint32_t> a_test, b_test;
        build_multihop_streams(ds, seed, ab, p1, p2, a_test, b_test);

        // 1..2: kNN baselines (only observe B->C, never A->C)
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

        // 3..4: Online-Linear (lr=0.02, l2=1e-3 and lr=0.15)
        for (int idx_m = 0; idx_m < 2; ++idx_m) {
            OnlineLinear lin(idx_m == 0 ? 0.02f : 0.15f, idx_m == 0 ? 1e-3f : 0.0f);
            for (const auto& tr : p1) lin.update(&ds.img_zca[tr.b_idx * D_IN], tr.target);
            for (const auto& tr : p2) lin.update(&ds.img_zca[tr.b_idx * D_IN], tr.target);
            all_runs[2 + idx_m].push_back(evaluate_multihop(ds, a_test, b_test, [&](const float* x, float p[3]) {
                lin.predict_probs(x, p);
            }));
        }

        // 5..6: Online-MLP (lr=0.02, l2=1e-3 and lr=0.12)
        for (int idx_m = 0; idx_m < 2; ++idx_m) {
            OnlineMLP mlp; mlp.init(seed, idx_m == 0 ? 0.02f : 0.12f, idx_m == 0 ? 1e-3f : 0.0f);
            for (const auto& tr : p1) mlp.update(&ds.img_zca[tr.b_idx * D_IN], tr.target);
            for (const auto& tr : p2) mlp.update(&ds.img_zca[tr.b_idx * D_IN], tr.target);
            all_runs[4 + idx_m].push_back(evaluate_multihop(ds, a_test, b_test, [&](const float* x, float p[3]) {
                std::vector<float> h; mlp.forward(x, h, p);
            }));
        }

        // 7..12: SC-2Hop variants
        SCMultiHopMedium base;
        base.init(seed);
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

        // 7. INTACT_IDLE
        {
            SCMultiHopMedium m = base;
            m.run_idle(T_IDLE_DEFAULT, pool, SCMultiHopMedium::IdleMode::INTACT, false);
            all_runs[6].push_back(evaluate_multihop(ds, a_test, b_test, [&](const float* x, float p[3]) {
                m.encode_input(x, pool, true); m.predict_probs(p);
            }));
            // 12. WEIGHT_TRANSPLANT
            SCMultiHopMedium tr_m; tr_m.init(seed);
            tr_m.transplant_durable_from(m);
            all_runs[11].push_back(evaluate_multihop(ds, a_test, b_test, [&](const float* x, float p[3]) {
                tr_m.encode_input(x, pool, true); tr_m.predict_probs(p);
            }));
        }
        // 8. NO_IDLE
        {
            SCMultiHopMedium m = base;
            m.run_idle(0, pool, SCMultiHopMedium::IdleMode::NO_IDLE, false);
            all_runs[7].push_back(evaluate_multihop(ds, a_test, b_test, [&](const float* x, float p[3]) {
                m.encode_input(x, pool, true); m.predict_probs(p);
            }));
        }
        // 9. ELAPSED_PASSIVE
        {
            SCMultiHopMedium m = base;
            m.run_idle(T_IDLE_DEFAULT, pool, SCMultiHopMedium::IdleMode::ELAPSED_PASSIVE, false);
            all_runs[8].push_back(evaluate_multihop(ds, a_test, b_test, [&](const float* x, float p[3]) {
                m.encode_input(x, pool, true); m.predict_probs(p);
            }));
        }
        // 10. SHAM_IDLE
        {
            SCMultiHopMedium m = base;
            m.run_idle(T_IDLE_DEFAULT, pool, SCMultiHopMedium::IdleMode::SHAM_SCRAMBLED, false);
            all_runs[9].push_back(evaluate_multihop(ds, a_test, b_test, [&](const float* x, float p[3]) {
                m.encode_input(x, pool, true); m.predict_probs(p);
            }));
        }
        // 11. FREEZE_PLAST
        {
            m_freeze.run_idle(T_IDLE_DEFAULT, pool, SCMultiHopMedium::IdleMode::INTACT, true);
            all_runs[10].push_back(evaluate_multihop(ds, a_test, b_test, [&](const float* x, float p[3]) {
                m_freeze.encode_input(x, pool, true); m_freeze.predict_probs(p);
            }));
        }
    }

    std::cout << "\n=== S4+S2 MULTI-HOP ENDOGENOUS BRIDGING (4 seeds: 6001..6004, N_B=36, N_A=36) ===\n";
    std::cout << std::left << std::setw(26) << "Model"
              << std::right << std::setw(8) << "B_All"
              << std::setw(8) << "B_D2"
              << std::setw(8) << "A_D1"
              << std::setw(8) << "A_D2"
              << std::setw(8) << "A_D3"
              << std::setw(8) << "A_All"
              << std::setw(8) << "A_D2F"
              << std::setw(8) << "A_Bri"
              << "\n";
    std::cout << std::string(90, '-') << "\n";
    for (size_t i = 0; i < names.size(); ++i) {
        double ba = 0, bd2 = 0, ad1 = 0, ad2 = 0, ad3 = 0, aa = 0, ad2f = 0, abr = 0;
        for (const auto& m : all_runs[i]) {
            ba += m.b_overall; bd2 += m.b_d_acc[1];
            ad1 += m.a_d_acc[0]; ad2 += m.a_d_acc[1]; ad3 += m.a_d_acc[2];
            aa += m.a_overall; ad2f += m.a_d2_false; abr += m.a_brier;
        }
        double n = static_cast<double>(all_runs[i].size());
        std::cout << std::left << std::setw(26) << names[i]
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
    }
    return 0;
}
