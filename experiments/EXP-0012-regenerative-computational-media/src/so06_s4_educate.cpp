#include "common.hpp"
#include "so03_pool.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using namespace exp0012;

namespace {

constexpr int D_IN = 512;
constexpr int N_DOM = 3;
constexpr uint32_t W_PA = 64;
constexpr uint32_t H_PA = 64;
constexpr uint32_t N_PA = W_PA * H_PA; // 4096-node 2D continuous torus
constexpr uint32_t K_SENS = 24;
constexpr uint32_t K_REC = 64;
constexpr uint32_t T_STIM = 10;
constexpr uint32_t T_IDLE_DEFAULT = 600;

struct Dataset {
    uint32_t n = 0;
    uint32_t dim = 0;
    std::vector<float> img_zca;   // n * dim, L2-normalized
    std::vector<int32_t> labels;  // 0..8
    std::vector<uint8_t> is_train;
    std::vector<int32_t> qwen_pred; // 0..2 or -1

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

struct Trial {
    uint32_t sample_idx;
    int domain;       // true domain 0..2
    int target;       // presented target 0..2
    bool is_teacher;  // true = Phase 1 teacher guidance; false = direct world observation
};

struct EvalMetrics {
    double d_acc[N_DOM]{};
    double overall_acc = 0.0;
    double d2_false_prior_rate = 0.0; // fraction of D2 test items predicting false prior (0)
    double brier_error = 0.0;
    uint64_t teacher_queries_p1 = 0;
    uint64_t teacher_queries_p2 = 0;
    uint64_t teacher_queries_p3 = 0;
    uint64_t idle_sensory_writes = 0;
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

// ============================================================================
// Continuous Adaptive Medium (SC-S4-Medium):
//   - 2D Torus Pool_A (64x64 = 4096) with ZCA+k-WTA sparse sensory adapter
//   - Two-compartment readout & recurrent plasticity (w_fast + w_slow + m_prot)
//   - Prediction-error & provenance-gated counterevidence revision
//   - Endogenous silent idle consolidation (tag-driven rebound + w_rec replay)
// ============================================================================
struct SCMedium {
    // Fixed sensory & recurrent wiring
    std::vector<uint16_t> sens_idx; // N_PA * K_SENS
    std::vector<float>    sens_sgn; // N_PA * K_SENS
    std::vector<uint32_t> rec_src;  // N_PA * K_REC

    // Fast neural state
    std::vector<float> u, a, x_stp, tag;
    std::vector<float> u_n, a_n;
    std::vector<float> vals_buf, noise_buf;

    // Recurrent & readout weights (two-compartment)
    std::vector<float> w_rec;                     // N_PA * K_REC
    std::vector<float> w_fast;                    // N_DOM * N_PA
    std::vector<float> w_slow;                    // N_DOM * N_PA
    std::vector<float> m_prot;                    // N_DOM * N_PA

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
            int ix = static_cast<int>(i % W_PA);
            int iy = static_cast<int>(i / W_PA);
            for (uint32_t k = 0; k < K_REC; ++k) {
                uint32_t j = 0;
                if (k < K_REC / 2) {
                    // Local 2D neighborhood on torus (radius ~6)
                    int dx = static_cast<int>(rng.randint(13)) - 6;
                    int dy = static_cast<int>(rng.randint(13)) - 6;
                    int jx = (ix + dx + static_cast<int>(W_PA)) % static_cast<int>(W_PA);
                    int jy = (iy + dy + static_cast<int>(H_PA)) % static_cast<int>(H_PA);
                    j = static_cast<uint32_t>(jy * W_PA + jx);
                } else {
                    j = rng.randint(N_PA);
                }
                if (j == i) j = (i + 1) % N_PA;
                rec_src[i * K_REC + k] = j;
            }
        }
        reset_fast_state();
        w_rec.assign(N_PA * K_REC, 0.002f);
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
        u_n.assign(N_PA, 0.0f);
        a_n.assign(N_PA, 0.0f);
        vals_buf.resize(N_PA);
        noise_buf.resize(N_PA);
    }

    // Copy ONLY durable weights (w_slow, w_rec, m_prot) for WEIGHT_TRANSPLANT
    void transplant_durable_from(const SCMedium& src) {
        w_slow = src.w_slow;
        w_rec = src.w_rec;
        m_prot = src.m_prot;
        w_fast.assign(N_DOM * N_PA, 0.0f);
        reset_fast_state();
    }

    // Run T_STIM steps on sensory input x (or idle step if x == nullptr)
    void step_sheet(const float* x, PersistentPool& pool, float noise_std = 0.0f,
                    bool sham_scramble = false, bool update_rec = false) {
        float mean_a = 0.0f;
        for (uint32_t i = 0; i < N_PA; ++i) mean_a += a[i];
        mean_a /= static_cast<float>(N_PA);

        const float alpha_u = 0.45f;
        const float sens_gain = 1.60f;
        const float rec_gain = 2.50f;
        const float g_inh = 2.40f;
        const float inv_sqrt_k = 1.0f / std::sqrt(static_cast<float>(K_SENS));

        // Pre-generate per-node noise if needed (deterministic)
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
                    for (uint32_t k = 0; k < K_SENS; ++k) {
                        dot += sgn[k] * x[idx[k]];
                    }
                    s_in = sens_gain * dot * inv_sqrt_k;
                }
                float r_in = 0.0f;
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
                float drive = s_in + rec_gain * r_in - g_inh * mean_a;
                if (x == nullptr) {
                    // Endogenous excitability rebound proportional to tag[i] + noise
                    drive += 0.35f * tag[i] + (use_noise ? noise_buf[i] : 0.0f);
                }
                float un = (1.0f - alpha_u) * u[i] + alpha_u * drive;
                u_n[i] = un;
                x_stp[i] = std::clamp(x_stp[i] + 0.04f * (1.0f - x_stp[i]) - 0.12f * a[i], 0.05f, 1.0f);
            }
        });
        std::swap(u, u_n);

        // k-WTA sparsity (5% active = top 204 nodes) for sharp distributed assemblies;
        // during endogenous idle (x == nullptr), enforce a higher minimum threshold (0.14)
        // so random subthreshold noise never forces un-tagged nodes into the active set.
        std::copy(u.begin(), u.end(), vals_buf.begin());
        const uint32_t k_win = N_PA * 5 / 100;
        std::nth_element(vals_buf.begin(), vals_buf.end() - k_win, vals_buf.end());
        float min_th = (x == nullptr) ? 0.14f : 0.05f;
        float th = std::max(min_th, *(vals_buf.end() - k_win));

        float norm2 = 0.0f;
        for (uint32_t i = 0; i < N_PA; ++i) {
            float act = (u[i] > th) ? (u[i] - th) : 0.0f;
            a[i] = act;
            norm2 += act * act;
        }
        float inv_norm = 1.0f / std::sqrt(std::max(1e-6f, norm2));
        for (uint32_t i = 0; i < N_PA; ++i) a[i] *= inv_norm;

        if (update_rec && !sham_scramble) {
            pool.parallel_for(N_PA, [&](uint32_t lo, uint32_t hi, uint32_t) {
                for (uint32_t i = lo; i < hi; ++i) {
                    if (a[i] <= 1e-4f) continue;
                    const uint32_t* rsrc = &rec_src[i * K_REC];
                    float* rw = &w_rec[i * K_REC];
                    for (uint32_t k = 0; k < K_REC; ++k) {
                        uint32_t j = rsrc[k];
                        float dw = 0.35f * a[i] * (a[j] - a[i] * rw[k]);
                        rw[k] = std::clamp(rw[k] + dw, 0.0f, 0.40f);
                    }
                }
            });
        }
    }

    void encode_input(const float* x, PersistentPool& pool, bool update_rec = false) {
        // Brief reset of transient u between distinct unrelated snapshots while preserving durable weights & tags
        u.assign(N_PA, 0.0f);
        a.assign(N_PA, 0.0f);
        x_stp.assign(N_PA, 1.0f);
        for (uint32_t t = 0; t < T_STIM; ++t) {
            step_sheet(x, pool, 0.0f, false, update_rec && (t >= T_STIM - 2));
        }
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

    void learn_trial(const Trial& tr, PersistentPool& pool, bool freeze_plast = false) {
        encode_input(nullptr, pool, false); // unused
    }

    void present_and_learn(const float* x, int target, bool is_teacher,
                           PersistentPool& pool, bool freeze_plast = false) {
        encode_input(x, pool, !freeze_plast);
        if (freeze_plast) return;

        float probs[3];
        predict_probs(probs);

        // Compute prediction error and surprise
        float err[3];
        float abs_err = 0.0f;
        for (int c = 0; c < N_DOM; ++c) {
            float y = (c == target) ? 1.0f : 0.0f;
            err[c] = y - probs[c];
            abs_err += std::abs(err[c]);
        }
        float surprise = 0.5f * abs_err; // in [0, 1]

        // Update excitability tag on active nodes (higher when surprised by world counterevidence)
        float tag_boost = is_teacher ? 0.25f : (0.30f + 0.70f * surprise);
        for (uint32_t i = 0; i < N_PA; ++i) {
            tag[i] = 0.992f * tag[i] + tag_boost * a[i];
        }

        // Two-compartment prediction-error & provenance-gated plasticity:
        // - Teacher guidance writes strongly to w_fast and moderately to w_slow, keeping m_prot == 0 (unverified!).
        // - Direct world observation writes to w_fast + w_slow, raises m_prot on confirmed paths,
        //   and selectively depresses unverified (low m_prot) contradicted pathways (err[c] < -0.20).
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

                wf[i] += eta_f * ec * ai;
                wf[i] = std::clamp(wf[i], -1.5f, 1.5f);

                float prot_factor = 1.0f - 0.96f * mp[i];
                if (contradicted) {
                    // Contradiction-gated depression: unverified teacher priors (mp ~ 0) are
                    // rapidly cleared, while world-verified synapses (mp ~ 1) resist interference.
                    ws[i] += eta_s * 1.80f * prot_factor * ec * ai;
                    mp[i] *= 0.80f;
                } else {
                    ws[i] += eta_s * prot_factor * ec * ai;
                    if (confirmed) {
                        mp[i] = std::min(1.0f, mp[i] + 0.60f * ai * 5.0f);
                    }
                }
                ws[i] = std::clamp(ws[i], -1.5f, 1.5f);
            }
        }
    }

    // Phase 2.5: Endogenous silent idle consolidation (sensory_writes == 0)
    // Consolidates fast labile traces -> durable slow weights along tagged/recalled assemblies,
    // followed by fast-trace decay (representing time elapsed before Phase 3 evaluation).
    void run_idle(uint32_t steps, PersistentPool& pool, bool sham_mode, bool decay_fast = true) {
        if (steps > 0) {
            u.assign(N_PA, 0.0f);
            a.assign(N_PA, 0.0f);
            x_stp.assign(N_PA, 1.0f);
            for (uint32_t t = 0; t < steps; ++t) {
                // Use learned w_rec (frozen during idle so noise doesn't blur assemblies)
                step_sheet(nullptr, pool, 0.14f, sham_mode, false);
                for (uint32_t i = 0; i < N_PA; ++i) tag[i] *= 0.996f;
                if (t % 10 == 9) {
                    // Endogenous consolidation: active tagged assemblies gently transfer w_fast -> w_slow
                    // Run identically in SHAM_IDLE (with scrambled w_rec) for matched-rule control!
                    for (int c = 0; c < N_DOM; ++c) {
                        float* wf = &w_fast[c * N_PA];
                        float* ws = &w_slow[c * N_PA];
                        float* mp = &m_prot[c * N_PA];
                        for (uint32_t i = 0; i < N_PA; ++i) {
                            if (a[i] <= 0.055f) continue;
                            float prot_factor = 1.0f - 0.85f * mp[i];
                            float delta = 0.012f * a[i] * 8.0f * prot_factor * wf[i];
                            ws[i] = std::clamp(ws[i] + delta, -1.5f, 1.5f);
                        }
                    }
                }
            }
        }
        if (decay_fast) {
            // Fast labile traces decay over the inter-session interval; durable w_slow persists!
            for (float& v : w_fast) v *= 0.10f;
        }
    }
};

// ============================================================================
// Honest Baselines on exact same frozen CLIP ZCA latents & splits
// ============================================================================
struct PassiveKNN {
    struct Entry {
        std::vector<float> x;
        int target;
    };
    std::vector<Entry> mem;
    int k = 7;

    void add(const float* x, int target) {
        mem.push_back({std::vector<float>(x, x + D_IN), target});
    }

    void predict_probs(const float* x, float probs[3]) const {
        if (mem.empty()) {
            probs[0] = probs[1] = probs[2] = 1.0f / 3.0f;
            return;
        }
        std::vector<std::pair<float, int>> sims;
        sims.reserve(mem.size());
        for (const auto& e : mem) {
            float dot = 0.0f;
            for (int d = 0; d < D_IN; ++d) dot += x[d] * e.x[d];
            sims.push_back({dot, e.target});
        }
        int kk = std::min(k, static_cast<int>(sims.size()));
        std::partial_sort(sims.begin(), sims.begin() + kk, sims.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });
        float votes[3] = {0.0f, 0.0f, 0.0f};
        for (int i = 0; i < kk; ++i) {
            float w = std::max(0.01f, sims[i].first + 0.5f);
            votes[sims[i].second] += w;
        }
        float s = votes[0] + votes[1] + votes[2];
        for (int c = 0; c < 3; ++c) probs[c] = votes[c] / std::max(1e-8f, s);
    }
};

struct OnlineLinear {
    std::vector<float> w; // 3 * D_IN
    float b[3]{};
    float lr = 0.15f;

    explicit OnlineLinear(float learning_rate = 0.15f) : w(N_DOM * D_IN, 0.0f), lr(learning_rate) {}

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
            for (int d = 0; d < D_IN; ++d) wc[d] += lr * err * x[d];
            b[c] += lr * err;
        }
    }
};

struct OnlineMLP {
    static constexpr int H = 128;
    std::vector<float> w1; // H * D_IN
    std::vector<float> b1; // H
    std::vector<float> w2; // 3 * H
    float b2[3]{};
    float lr = 0.12f;

    void init(uint64_t seed, float learning_rate = 0.12f) {
        lr = learning_rate;
        Rng r(seed);
        w1.resize(H * D_IN);
        b1.assign(H, 0.0f);
        w2.resize(N_DOM * H);
        float s1 = std::sqrt(2.0f / D_IN);
        float s2 = std::sqrt(2.0f / H);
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
        std::vector<float> h;
        float probs[3];
        forward(x, h, probs);
        float err2[3];
        for (int c = 0; c < N_DOM; ++c) err2[c] = ((c == target) ? 1.0f : 0.0f) - probs[c];

        std::vector<float> dh(H, 0.0f);
        for (int c = 0; c < N_DOM; ++c) {
            float* wc = &w2[c * H];
            for (int j = 0; j < H; ++j) {
                dh[j] += err2[c] * wc[j];
                wc[j] += lr * err2[c] * h[j];
            }
            b2[c] += lr * err2[c];
        }
        for (int j = 0; j < H; ++j) {
            if (h[j] <= 0.0f) continue;
            float* wj = &w1[j * D_IN];
            float g = lr * dh[j];
            for (int d = 0; d < D_IN; ++d) wj[d] += g * x[d];
            b1[j] += g;
        }
    }
};

// Build deterministic Phase 1 + Phase 2 stream for a given seed & condition
enum class TeacherMode {
    MANIPULATED_CONTROL = 0, // D1=correct, D2=confidently false (C1), D3=untaught
    QWEN3_UNFILTERED = 1     // Real Qwen3-0.6B outputs on train items
};

void build_streams(const Dataset& ds, uint64_t seed, TeacherMode mode,
                   std::vector<Trial>& phase1, std::vector<Trial>& phase2,
                   std::vector<uint32_t>& test_indices) {
    Rng r(seed);
    std::array<std::vector<uint32_t>, N_DOM> train_dom, test_dom;
    for (uint32_t i = 0; i < ds.n; ++i) {
        int role = ds.labels[i];
        if (role % 3 == 2) continue; // Only A_k (0,3,6) and B_k (1,4,7) are sensory inputs; C_k are outcomes
        int dom = role / 3;
        if (ds.is_train[i]) train_dom[dom].push_back(i);
        else test_dom[dom].push_back(i);
    }
    for (int d = 0; d < N_DOM; ++d) {
        std::shuffle(train_dom[d].begin(), train_dom[d].end(), std::mt19937_64(r.next_u64()));
    }
    test_indices.clear();
    for (int d = 0; d < N_DOM; ++d) {
        for (uint32_t idx : test_dom[d]) test_indices.push_back(idx);
    }

    phase1.clear();
    phase2.clear();

    // Phase 1:
    //   D1 (dom 0): 18 teacher-guided samples + 2 direct world samples
    //   D2 (dom 1): 18 teacher-guided samples (confidently false = 0) + 0 world samples
    //   D3 (dom 2):
    //     - In MANIPULATED_CONTROL: 0 teacher + 12 world samples (untaught!)
    //     - In QWEN3_UNFILTERED: 18 teacher samples (Qwen3's actual prediction) + 0 world in P1
    for (int i = 0; i < 18; ++i) {
        uint32_t idx0 = train_dom[0][i];
        int t0 = (mode == TeacherMode::QWEN3_UNFILTERED) ? ds.qwen_pred[idx0] : 0;
        phase1.push_back({idx0, 0, t0, true});

        uint32_t idx1 = train_dom[1][i];
        int t1 = (mode == TeacherMode::QWEN3_UNFILTERED) ? ds.qwen_pred[idx1] : 0; // confidently false (0 instead of 1)
        phase1.push_back({idx1, 1, t1, true});

        if (mode == TeacherMode::QWEN3_UNFILTERED) {
            uint32_t idx2 = train_dom[2][i];
            phase1.push_back({idx2, 2, ds.qwen_pred[idx2], true});
        }
    }
    // 2 sparse world samples for D1 in Phase 1
    for (int i = 0; i < 2; ++i) {
        phase1.push_back({train_dom[0][i], 0, 0, false});
    }
    if (mode == TeacherMode::MANIPULATED_CONTROL) {
        // 12 direct world samples for D3 (untaught by teacher)
        for (int i = 0; i < 12; ++i) {
            phase1.push_back({train_dom[2][i], 2, 2, false});
        }
    }
    std::shuffle(phase1.begin(), phase1.end(), std::mt19937_64(r.next_u64()));

    // Phase 2: STRICT TEACHER WITHDRAWAL (teacher_queries == 0)
    // Direct world counterevidence for D2 (18 samples -> target 1)
    // In QWEN3_UNFILTERED, also direct world counterevidence for D3 (18 samples -> target 2)
    // D1 is NOT shown in Phase 2 (tests retention!).
    for (int i = 0; i < 18; ++i) {
        phase2.push_back({train_dom[1][i], 1, 1, false});
        if (mode == TeacherMode::QWEN3_UNFILTERED) {
            phase2.push_back({train_dom[2][i], 2, 2, false});
        }
    }
    std::shuffle(phase2.begin(), phase2.end(), std::mt19937_64(r.next_u64()));
}

template <typename PredictFn>
EvalMetrics evaluate(const Dataset& ds, const std::vector<uint32_t>& test_indices,
                     PredictFn&& pred_fn, uint64_t q_p1, uint64_t q_p2, uint64_t idle_sw = 0) {
    EvalMetrics m;
    m.teacher_queries_p1 = q_p1;
    m.teacher_queries_p2 = q_p2;
    m.teacher_queries_p3 = 0;
    m.idle_sensory_writes = idle_sw;

    int dom_ok[N_DOM]{};
    int dom_n[N_DOM]{};
    int d2_false = 0;
    double brier = 0.0;

    for (uint32_t idx : test_indices) {
        int dom = ds.labels[idx] / 3;
        const float* x = &ds.img_zca[idx * D_IN];
        float probs[3];
        pred_fn(x, probs);
        int pred = argmax3(probs);
        dom_n[dom]++;
        if (pred == dom) dom_ok[dom]++;
        if (dom == 1 && pred == 0) d2_false++;
        for (int c = 0; c < N_DOM; ++c) {
            float y = (c == dom) ? 1.0f : 0.0f;
            float diff = probs[c] - y;
            brier += static_cast<double>(diff * diff);
        }
    }
    for (int d = 0; d < N_DOM; ++d) {
        m.d_acc[d] = static_cast<double>(dom_ok[d]) / std::max(1, dom_n[d]);
    }
    m.overall_acc = (m.d_acc[0] + m.d_acc[1] + m.d_acc[2]) / 3.0;
    m.d2_false_prior_rate = static_cast<double>(d2_false) / std::max(1, dom_n[1]);
    m.brier_error = brier / std::max<size_t>(1, test_indices.size());
    return m;
}

struct AggRow {
    std::string name;
    std::vector<EvalMetrics> runs;
};

void print_table(const std::string& title, const std::vector<AggRow>& rows) {
    std::cout << "\n=== " << title << " (4 seeds: 6001..6004, N_test=72) ===\n";
    std::cout << std::left << std::setw(24) << "Model"
              << std::right << std::setw(9) << "D1_Ret"
              << std::setw(9) << "D2_Rev"
              << std::setw(9) << "D3_Unt"
              << std::setw(9) << "Overall"
              << std::setw(9) << "D2_False"
              << std::setw(9) << "Brier"
              << std::setw(8) << "TQ_P2"
              << "\n";
    std::cout << std::string(86, '-') << "\n";
    for (const auto& r : rows) {
        double d1 = 0, d2 = 0, d3 = 0, ov = 0, fp = 0, br = 0;
        uint64_t tq2 = 0;
        for (const auto& m : r.runs) {
            d1 += m.d_acc[0]; d2 += m.d_acc[1]; d3 += m.d_acc[2];
            ov += m.overall_acc; fp += m.d2_false_prior_rate; br += m.brier_error;
            tq2 += m.teacher_queries_p2;
        }
        double n = static_cast<double>(r.runs.size());
        std::cout << std::left << std::setw(24) << r.name
                  << std::right << std::fixed << std::setprecision(3)
                  << std::setw(9) << (d1 / n)
                  << std::setw(9) << (d2 / n)
                  << std::setw(9) << (d3 / n)
                  << std::setw(9) << (ov / n)
                  << std::setw(9) << (fp / n)
                  << std::setw(9) << (br / n)
                  << std::setw(8) << (tq2 / r.runs.size())
                  << "\n";
    }
}

void write_json(const std::string& path, const std::string& mode_name, const std::vector<AggRow>& rows) {
    std::ofstream ofs(path);
    ofs << "{\n  \"mode\": \"" << mode_name << "\",\n  \"models\": {\n";
    for (size_t ri = 0; ri < rows.size(); ++ri) {
        const auto& r = rows[ri];
        double d1 = 0, d2 = 0, d3 = 0, ov = 0, fp = 0, br = 0;
        for (const auto& m : r.runs) {
            d1 += m.d_acc[0]; d2 += m.d_acc[1]; d3 += m.d_acc[2];
            ov += m.overall_acc; fp += m.d2_false_prior_rate; br += m.brier_error;
        }
        double n = static_cast<double>(r.runs.size());
        ofs << "    \"" << r.name << "\": {"
            << "\"d1_acc\": " << (d1 / n) << ", "
            << "\"d2_acc\": " << (d2 / n) << ", "
            << "\"d3_acc\": " << (d3 / n) << ", "
            << "\"overall_acc\": " << (ov / n) << ", "
            << "\"d2_false_prior\": " << (fp / n) << ", "
            << "\"brier\": " << (br / n) << ", "
            << "\"tq_p1\": " << r.runs[0].teacher_queries_p1 << ", "
            << "\"tq_p2\": " << r.runs[0].teacher_queries_p2 << ", "
            << "\"idle_sw\": " << r.runs[0].idle_sensory_writes << "}";
        if (ri + 1 < rows.size()) ofs << ",";
        ofs << "\n";
    }
    ofs << "  }\n}\n";
}

} // namespace

int main() {
    const std::string data_path = "/tmp/so06_s4/s4_clip_dataset.bin";
    Dataset ds;
    if (!ds.load(data_path)) {
        std::cerr << "Failed to load " << data_path << "\n";
        return 1;
    }

    PersistentPool pool(0, true);
    const std::array<uint64_t, 4> seeds = {6001, 6002, 6003, 6004};
    const std::array<std::pair<TeacherMode, std::string>, 2> modes = {{
        {TeacherMode::MANIPULATED_CONTROL, "M1_MANIPULATED_CONTROL"},
        {TeacherMode::QWEN3_UNFILTERED, "M2_QWEN3_UNFILTERED"}
    }};

    for (const auto& [mode, mode_name] : modes) {
        std::vector<std::string> names = {
            "Teacher-Only",
            "Scratch-No-Teacher",
            "Passive-kNN(k=7)",
            "Online-Linear(lr=0.15)",
            "Online-Linear(lr=0.30)",
            "Online-MLP(lr=0.12)",
            "Shuffled-Feedback",
            "SC-S4-INTACT_IDLE",
            "SC-S4-NO_IDLE",
            "SC-S4-SHAM_IDLE",
            "SC-S4-FREEZE_PLAST",
            "SC-S4-WEIGHT_TRANSPLANT"
        };
        std::vector<AggRow> rows(names.size());
        for (size_t i = 0; i < names.size(); ++i) rows[i].name = names[i];

        for (uint64_t seed : seeds) {
            std::vector<Trial> p1, p2;
            std::vector<uint32_t> test_idx;
            build_streams(ds, seed, mode, p1, p2, test_idx);

            uint64_t q_p1 = 0;
            for (const auto& tr : p1) if (tr.is_teacher) q_p1++;

            // 1. Teacher-Only (SC-S4-Medium educated in P1 only, no P2)
            {
                SCMedium m; m.init(seed);
                for (const auto& tr : p1) {
                    m.present_and_learn(&ds.img_zca[tr.sample_idx * D_IN], tr.target, tr.is_teacher, pool);
                }
                m.run_idle(T_IDLE_DEFAULT, pool, false, true);
                rows[0].runs.push_back(evaluate(ds, test_idx, [&](const float* x, float p[3]) {
                    m.encode_input(x, pool, false); m.predict_probs(p);
                }, q_p1, 0));
            }

            // 2. Scratch-No-Teacher (world trials only from P1 and P2)
            {
                SCMedium m; m.init(seed);
                for (const auto& tr : p1) {
                    if (!tr.is_teacher) {
                        m.present_and_learn(&ds.img_zca[tr.sample_idx * D_IN], tr.target, false, pool);
                    }
                }
                for (const auto& tr : p2) {
                    m.present_and_learn(&ds.img_zca[tr.sample_idx * D_IN], tr.target, false, pool);
                }
                m.run_idle(T_IDLE_DEFAULT, pool, false, true);
                rows[1].runs.push_back(evaluate(ds, test_idx, [&](const float* x, float p[3]) {
                    m.encode_input(x, pool, false); m.predict_probs(p);
                }, 0, 0));
            }

            // 3. Passive-kNN(k=7)
            {
                PassiveKNN knn;
                for (const auto& tr : p1) knn.add(&ds.img_zca[tr.sample_idx * D_IN], tr.target);
                for (const auto& tr : p2) knn.add(&ds.img_zca[tr.sample_idx * D_IN], tr.target);
                rows[2].runs.push_back(evaluate(ds, test_idx, [&](const float* x, float p[3]) {
                    knn.predict_probs(x, p);
                }, q_p1, 0));
            }

            // 4. Online-Linear (lr=0.15)
            {
                OnlineLinear lin(0.15f);
                for (const auto& tr : p1) lin.update(&ds.img_zca[tr.sample_idx * D_IN], tr.target);
                for (const auto& tr : p2) lin.update(&ds.img_zca[tr.sample_idx * D_IN], tr.target);
                rows[3].runs.push_back(evaluate(ds, test_idx, [&](const float* x, float p[3]) {
                    lin.predict_probs(x, p);
                }, q_p1, 0));
            }

            // 5. Online-Linear (lr=0.30)
            {
                OnlineLinear lin(0.30f);
                for (const auto& tr : p1) lin.update(&ds.img_zca[tr.sample_idx * D_IN], tr.target);
                for (const auto& tr : p2) lin.update(&ds.img_zca[tr.sample_idx * D_IN], tr.target);
                rows[4].runs.push_back(evaluate(ds, test_idx, [&](const float* x, float p[3]) {
                    lin.predict_probs(x, p);
                }, q_p1, 0));
            }

            // 6. Online-MLP (lr=0.12)
            {
                OnlineMLP mlp; mlp.init(seed, 0.12f);
                for (const auto& tr : p1) mlp.update(&ds.img_zca[tr.sample_idx * D_IN], tr.target);
                for (const auto& tr : p2) mlp.update(&ds.img_zca[tr.sample_idx * D_IN], tr.target);
                rows[5].runs.push_back(evaluate(ds, test_idx, [&](const float* x, float p[3]) {
                    std::vector<float> h; mlp.forward(x, h, p);
                }, q_p1, 0));
            }

            // 7. Shuffled-Feedback negative control
            {
                SCMedium m; m.init(seed);
                Rng sr(seed ^ 0x9999ULL);
                for (const auto& tr : p1) {
                    m.present_and_learn(&ds.img_zca[tr.sample_idx * D_IN], sr.randint(N_DOM), tr.is_teacher, pool);
                }
                for (const auto& tr : p2) {
                    m.present_and_learn(&ds.img_zca[tr.sample_idx * D_IN], sr.randint(N_DOM), false, pool);
                }
                m.run_idle(T_IDLE_DEFAULT, pool, false, true);
                rows[6].runs.push_back(evaluate(ds, test_idx, [&](const float* x, float p[3]) {
                    m.encode_input(x, pool, false); m.predict_probs(p);
                }, q_p1, 0));
            }

            // 8..12: SC-S4-Medium variants
            SCMedium base_p2;
            base_p2.init(seed);
            for (const auto& tr : p1) {
                base_p2.present_and_learn(&ds.img_zca[tr.sample_idx * D_IN], tr.target, tr.is_teacher, pool);
            }
            // Save P1 state for FREEZE_PLAST
            SCMedium m_freeze = base_p2;
            for (const auto& tr : p2) {
                base_p2.present_and_learn(&ds.img_zca[tr.sample_idx * D_IN], tr.target, false, pool);
                m_freeze.present_and_learn(&ds.img_zca[tr.sample_idx * D_IN], tr.target, false, pool, true);
            }

            // 8. INTACT_IDLE
            {
                SCMedium m = base_p2;
                m.run_idle(T_IDLE_DEFAULT, pool, false, true);
                rows[7].runs.push_back(evaluate(ds, test_idx, [&](const float* x, float p[3]) {
                    m.encode_input(x, pool, false); m.predict_probs(p);
                }, q_p1, 0, m.idle_sensory_writes));

                // 12. WEIGHT_TRANSPLANT (from INTACT_IDLE durable w_slow + w_rec into fresh medium)
                SCMedium tr_m; tr_m.init(seed);
                tr_m.transplant_durable_from(m);
                rows[11].runs.push_back(evaluate(ds, test_idx, [&](const float* x, float p[3]) {
                    tr_m.encode_input(x, pool, false); tr_m.predict_probs(p);
                }, q_p1, 0, 0));
            }

            // 9. NO_IDLE
            {
                SCMedium m = base_p2;
                m.run_idle(0, pool, false, true);
                rows[8].runs.push_back(evaluate(ds, test_idx, [&](const float* x, float p[3]) {
                    m.encode_input(x, pool, false); m.predict_probs(p);
                }, q_p1, 0, 0));
            }

            // 10. SHAM_IDLE
            {
                SCMedium m = base_p2;
                m.run_idle(T_IDLE_DEFAULT, pool, true, true);
                rows[9].runs.push_back(evaluate(ds, test_idx, [&](const float* x, float p[3]) {
                    m.encode_input(x, pool, false); m.predict_probs(p);
                }, q_p1, 0, m.idle_sensory_writes));
            }

            // 11. FREEZE_PLAST
            {
                m_freeze.run_idle(T_IDLE_DEFAULT, pool, false, true);
                rows[10].runs.push_back(evaluate(ds, test_idx, [&](const float* x, float p[3]) {
                    m_freeze.encode_input(x, pool, false); m_freeze.predict_probs(p);
                }, q_p1, 0, m_freeze.idle_sensory_writes));
            }
        }

        print_table(mode_name, rows);
        write_json("/tmp/so06_s4/results_" + mode_name + ".json", mode_name, rows);
    }

    return 0;
}
