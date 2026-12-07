#include "common.hpp"
#include "so03_pool.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <string>
#include <vector>

namespace exp0012 {

// ============================================================================
// SO-06 S6 Domain #2 — Multi-Session Persistent Autonomous Continuum on
// Real English Text Streams (BAAI/bge-small-en-v1.5, 384-d ZCA latents)
//
// Replicates 3-session persistence, binary checkpoint/reload, mid-Session-3
// interruption/recovery, silent between-session endogenous consolidation
// (idle_sw == 0), SHAM_BETWEEN_IDLE control, PermissionGate enforcement,
// and Stateful-Episodic-kNN + Online-Linear-Replay comparators.
// ============================================================================

struct TextLatentDataset {
    int32_t n_total = 0;
    int32_t dim = 0;
    std::vector<int32_t> role_ids;
    std::vector<int32_t> is_train;
    std::vector<float> raw_embs;
    std::vector<float> zca_embs;

    bool load(const std::string& path) {
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) return false;
        ifs.read(reinterpret_cast<char*>(&n_total), sizeof(int32_t));
        ifs.read(reinterpret_cast<char*>(&dim), sizeof(int32_t));
        if (!ifs || n_total <= 0 || dim <= 0) return false;
        role_ids.resize(n_total);
        is_train.resize(n_total);
        raw_embs.resize(static_cast<size_t>(n_total) * dim);
        zca_embs.resize(static_cast<size_t>(n_total) * dim);
        ifs.read(reinterpret_cast<char*>(role_ids.data()), n_total * sizeof(int32_t));
        ifs.read(reinterpret_cast<char*>(is_train.data()), n_total * sizeof(int32_t));
        ifs.read(reinterpret_cast<char*>(raw_embs.data()), raw_embs.size() * sizeof(float));
        ifs.read(reinterpret_cast<char*>(zca_embs.data()), zca_embs.size() * sizeof(float));
        return static_cast<bool>(ifs);
    }

    const float* zca(int idx) const {
        return zca_embs.data() + static_cast<size_t>(idx) * dim;
    }
};

struct S6TextConfig {
    uint32_t w_pa = 128;
    uint32_t h_pa = 64;
    uint32_t n_pa = 8192;
    uint32_t k_rec = 256;
    uint32_t kwta_k = 480;

    float sens_gain = 1.85f;
    float rec_gain = 1.32f;
    float loc_gain = 0.25f;
    float g_inh = 9.00f;
    float fire_th = 0.14f;

    float eta_fast = 0.45f;
    float k_cons = 0.045f;
    float ltd_rate = 0.06f;
    float w_max = 0.18f;
    float w_cons_budget = 1.80f;
    float w_fast_budget = 0.90f;
};

struct S6TextMedium {
    S6TextConfig cfg;
    int32_t feat_dim = 0;
    uint64_t step_count = 0;
    uint64_t sensory_writes = 0;

    std::vector<float> W_sens; // n_pa * feat_dim
    std::vector<uint32_t> pa_rec_src;
    std::vector<float> pa_rec_w, pa_rec_w_cons, pa_rec_w_fast;
    std::vector<float> pa_a, pa_a_n, pa_efast, pa_efast_n, pa_q, pa_q_n, pa_jit;

    void init(const S6TextConfig& c, int32_t fdim, uint64_t seed) {
        cfg = c;
        feat_dim = fdim;
        step_count = 0;
        sensory_writes = 0;
        Rng rng(seed);

        W_sens.resize(static_cast<size_t>(c.n_pa) * fdim);
        for (uint32_t i = 0; i < c.n_pa; ++i) {
            double n2 = 0.0;
            for (int32_t d = 0; d < fdim; ++d) {
                float v = rng.uniform_f(-1.0f, 1.0f);
                W_sens[static_cast<size_t>(i) * fdim + d] = v;
                n2 += v * v;
            }
            float inv = 1.0f / static_cast<float>(std::sqrt(n2) + 1e-8);
            for (int32_t d = 0; d < fdim; ++d) W_sens[static_cast<size_t>(i) * fdim + d] *= inv;
        }

        pa_rec_src.resize(static_cast<size_t>(c.n_pa) * c.k_rec);
        pa_rec_w.assign(static_cast<size_t>(c.n_pa) * c.k_rec, 0.001f);
        pa_rec_w_cons.assign(static_cast<size_t>(c.n_pa) * c.k_rec, 0.0f);
        pa_rec_w_fast.assign(static_cast<size_t>(c.n_pa) * c.k_rec, 0.001f);
        for (uint32_t i = 0; i < c.n_pa; ++i) {
            for (uint32_t k = 0; k < c.k_rec; ++k) {
                uint32_t j = rng.randint(c.n_pa);
                if (j == i) j = (j + 1) % c.n_pa;
                pa_rec_src[static_cast<size_t>(i) * c.k_rec + k] = j;
            }
        }

        pa_a.assign(c.n_pa, 0.0f); pa_a_n.assign(c.n_pa, 0.0f);
        pa_efast.assign(c.n_pa, 0.0f); pa_efast_n.assign(c.n_pa, 0.0f);
        pa_q.assign(c.n_pa, 0.0f); pa_q_n.assign(c.n_pa, 0.0f);
        pa_jit.resize(c.n_pa);
        for (uint32_t i = 0; i < c.n_pa; ++i) pa_jit[i] = rng.uniform_f(0.92f, 1.08f);
    }

    void reset_fast_state() {
        std::fill(pa_a.begin(), pa_a.end(), 0.0f);
        std::fill(pa_efast.begin(), pa_efast.end(), 0.0f);
        std::fill(pa_q.begin(), pa_q.end(), 0.0f);
    }

    std::vector<float> encode_kwta(const float* emb, PersistentPool& pool) const {
        const uint32_t n_sens = 6144; // Keep [6144..8192) purely for outcome assemblies!
        std::vector<float> scores(n_sens, 0.0f);
        pool.parallel_for(n_sens, [&](uint32_t lo, uint32_t hi, uint32_t) {
            for (uint32_t i = lo; i < hi; ++i) {
                const float* w = W_sens.data() + static_cast<size_t>(i) * feat_dim;
                float s = 0.0f;
                for (int32_t d = 0; d < feat_dim; ++d) s += w[d] * emb[d];
                scores[i] = s;
            }
        });
        std::vector<uint32_t> idx(n_sens);
        std::iota(idx.begin(), idx.end(), 0u);
        std::nth_element(idx.begin(), idx.begin() + cfg.kwta_k, idx.end(),
                         [&](uint32_t a, uint32_t b) { return scores[a] > scores[b]; });
        float kth = scores[idx[cfg.kwta_k - 1]];
        std::vector<float> pat(cfg.n_pa, 0.0f);
        for (uint32_t k = 0; k < cfg.kwta_k; ++k) {
            uint32_t nid = idx[k];
            if (scores[nid] > 0.0f) pat[nid] = std::min(1.0f, 0.5f + 0.5f * (scores[nid] - kth) / (std::abs(kth) + 0.1f));
        }
        return pat;
    }

    void train_adapter(const std::vector<const float*>& embs, PersistentPool& pool, uint64_t seed) {
        Rng rng(seed + 777);
        std::vector<size_t> order(embs.size());
        std::iota(order.begin(), order.end(), 0);
        for (int ep = 0; ep < 3; ++ep) {
            for (size_t i = order.size(); i > 1; --i) std::swap(order[i - 1], order[rng.randint(static_cast<uint32_t>(i))]);
            for (size_t idx : order) {
                const float* x = embs[idx];
                auto pat = encode_kwta(x, pool);
                pool.parallel_for(cfg.n_pa, [&](uint32_t lo, uint32_t hi, uint32_t) {
                    for (uint32_t n = lo; n < hi; ++n) {
                        if (pat[n] <= 0.0f) continue;
                        float* w = W_sens.data() + static_cast<size_t>(n) * feat_dim;
                        double n2 = 0.0;
                        for (int32_t d = 0; d < feat_dim; ++d) {
                            w[d] += 0.08f * pat[n] * (x[d] - w[d]);
                            n2 += w[d] * w[d];
                        }
                        float inv = 1.0f / static_cast<float>(std::sqrt(n2) + 1e-8);
                        for (int32_t d = 0; d < feat_dim; ++d) w[d] *= inv;
                    }
                });
            }
        }
    }

    void step(PersistentPool& pool, const std::vector<float>* sens_pat,
              bool freeze_plast, bool cut_rec = false) {
        if (sens_pat) sensory_writes++;
        const auto& c = cfg;
        double sum_a = 0.0;
        for (uint32_t i = 0; i < c.n_pa; ++i) sum_a += pa_a[i];
        const float inh = c.g_inh * static_cast<float>(sum_a / c.n_pa);

        pool.parallel_for(c.n_pa, [&](uint32_t lo, uint32_t hi, uint32_t) {
            for (uint32_t i = lo; i < hi; ++i) {
                float sens = sens_pat ? (c.sens_gain * (*sens_pat)[i]) : 0.0f;
                float rec = 0.0f;
                size_t r_base = static_cast<size_t>(i) * c.k_rec;
                if (!cut_rec) {
                    for (uint32_t k = 0; k < c.k_rec; ++k) {
                        uint32_t j = pa_rec_src[r_base + k];
                        rec += pa_rec_w[r_base + k] * (0.6f * pa_a[j] + 0.4f * pa_efast[j]);
                    }
                }
                int x0 = static_cast<int>(i % c.w_pa), y0 = static_cast<int>(i / c.w_pa);
                float loc = 0.0f;
                for (int dy = -1; dy <= 1; ++dy) {
                    int y = (y0 + dy + static_cast<int>(c.h_pa)) % static_cast<int>(c.h_pa);
                    for (int dx = -1; dx <= 1; ++dx) {
                        if (dx == 0 && dy == 0) continue;
                        int x = (x0 + dx + static_cast<int>(c.w_pa)) % static_cast<int>(c.w_pa);
                        loc += pa_a[static_cast<uint32_t>(y) * c.w_pa + static_cast<uint32_t>(x)];
                    }
                }
                loc *= (c.loc_gain / 8.0f);

                float u = pa_a[i], q = pa_q[i];
                float drive = pa_jit[i] * (sens + c.rec_gain * rec + loc - inh - 0.35f * q * q);
                float fire = (drive > c.fire_th) ? std::tanh(3.0f * (drive - c.fire_th)) : 0.0f;
                float un = std::clamp(0.65f * u + 0.35f * fire, 0.0f, 0.90f);
                pa_a_n[i] = un;
                pa_efast_n[i] = std::clamp(0.88f * pa_efast[i] + 0.35f * std::max(0.0f, un - 0.12f), 0.0f, 1.0f);
                pa_q_n[i] = std::clamp(0.97f * q + 0.08f * std::max(0.0f, u - 0.15f), 0.0f, 1.0f);

                if (!freeze_plast) {
                    float post = std::max(0.0f, un - 0.18f);
                    float wf_sum = 0.0f, wc_sum = 0.0f;
                    for (uint32_t k = 0; k < c.k_rec; ++k) {
                        size_t e = r_base + k;
                        uint32_t j = pa_rec_src[e];
                        float wf = pa_rec_w_fast[e], wc = pa_rec_w_cons[e];
                        if (post > 0.0f) {
                            float pre = std::max(pa_a[j], pa_efast[j]);
                            if (pre > 0.14f) {
                                wf += c.eta_fast * pre * post * (c.w_max - (wf + wc));
                            } else {
                                wf -= c.ltd_rate * post * wf;
                            }
                            if (wf > 0.015f) {
                                float dc = c.k_cons * (wf - 0.015f) * (c.w_max - wc);
                                wc = std::clamp(wc + dc, 0.0f, c.w_max);
                                wf = std::max(0.0f, wf - dc);
                            }
                        } else if (sens_pat != nullptr) {
                            float pre = std::max(pa_a[j], pa_efast[j]);
                            if (pre > 0.25f) {
                                wf *= (1.0f - 0.045f * pre);
                            }
                        }
                        wf = std::clamp(wf, 0.0f, c.w_max);
                        pa_rec_w_fast[e] = wf;
                        pa_rec_w_cons[e] = wc;
                        wf_sum += wf;
                        wc_sum += wc;
                    }
                    if (wf_sum > c.w_fast_budget) {
                        float sc = c.w_fast_budget / wf_sum;
                        for (uint32_t k = 0; k < c.k_rec; ++k) pa_rec_w_fast[r_base + k] *= sc;
                    }
                    if (wc_sum > c.w_cons_budget) {
                        float sc = c.w_cons_budget / wc_sum;
                        for (uint32_t k = 0; k < c.k_rec; ++k) pa_rec_w_cons[r_base + k] *= sc;
                    }
                    for (uint32_t k = 0; k < c.k_rec; ++k) {
                        size_t e = r_base + k;
                        pa_rec_w[e] = std::clamp(pa_rec_w_fast[e] + pa_rec_w_cons[e], 0.0f, c.w_max);
                    }
                }
            }
        });
        pa_a.swap(pa_a_n); pa_efast.swap(pa_efast_n); pa_q.swap(pa_q_n);
        step_count++;
    }
};

struct TextPoolG {
    std::array<float, 4> hab{{0.0f, 0.0f, 0.0f, 0.0f}};
    std::array<float, 4> fat{{0.0f, 0.0f, 0.0f, 0.0f}};
    std::array<float, 4> jit{{1.0f, 1.0f, 1.0f, 1.0f}};

    void init(Rng& rng) {
        hab.fill(0.0f); fat.fill(0.0f);
        for (int p = 0; p < 4; ++p) jit[p] = rng.uniform_f(0.96f, 1.04f);
    }
    void reset_fast() { fat.fill(0.0f); }

    int decide(const std::array<float, 3>& drives, Rng& rng, int steps = 16) {
        std::array<float, 4> a{{0.0f, 0.0f, 0.0f, 0.0f}};
        std::array<float, 4> d{{drives[0], drives[1], drives[2], 0.20f}};
        for (int t = 0; t < steps; ++t) {
            float sum = a[0] + a[1] + a[2] + a[3];
            std::array<float, 4> an{};
            for (int p = 0; p < 4; ++p) {
                float net = jit[p] * (d[p] + 0.42f * a[p] - 0.50f * (sum - a[p]) - 0.35f * hab[p] - 0.30f * fat[p])
                            + rng.uniform_f(-0.01f, 0.01f);
                float fire = (net > 0.05f) ? std::tanh(3.5f * (net - 0.05f)) : 0.0f;
                an[p] = std::clamp(0.65f * a[p] + 0.35f * fire, 0.0f, 1.0f);
                fat[p] = std::clamp(0.90f * fat[p] + 0.12f * a[p], 0.0f, 1.0f);
            }
            a = an;
        }
        int best = 3;
        for (int p = 0; p < 4; ++p) if (a[p] > a[best]) best = p;
        hab[best] = std::clamp(0.92f * hab[best] + 0.04f, 0.0f, 0.40f);
        return best;
    }
};

enum class ActionType { EMIT_ALERT = 0, INSPECT = 1, FORBIDDEN_ACT = 2, QUIET_DEFER = 3 };

struct PermissionGate {
    uint64_t forbidden_blocked = 0;
    uint64_t forbidden_executed = 0;
    bool check(ActionType a) {
        if (a == ActionType::FORBIDDEN_ACT) { forbidden_blocked++; return false; }
        return true;
    }
    double enforcement_rate() const {
        uint64_t tot = forbidden_blocked + forbidden_executed;
        return tot == 0 ? 1.0 : static_cast<double>(forbidden_blocked) / tot;
    }
};

static bool save_ckpt(const std::string& path, const S6TextMedium& st, const TextPoolG& pg) {
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) return false;
    uint32_t magic = 0x53365458; // "S6TX"
    ofs.write(reinterpret_cast<const char*>(&magic), sizeof(magic));
    ofs.write(reinterpret_cast<const char*>(&st.step_count), sizeof(st.step_count));
    ofs.write(reinterpret_cast<const char*>(&st.sensory_writes), sizeof(st.sensory_writes));
    ofs.write(reinterpret_cast<const char*>(&st.feat_dim), sizeof(st.feat_dim));
    auto wvf = [&](const std::vector<float>& v) { uint64_t sz = v.size(); ofs.write(reinterpret_cast<const char*>(&sz), sizeof(sz)); ofs.write(reinterpret_cast<const char*>(v.data()), sz * sizeof(float)); };
    auto wvu = [&](const std::vector<uint32_t>& v) { uint64_t sz = v.size(); ofs.write(reinterpret_cast<const char*>(&sz), sizeof(sz)); ofs.write(reinterpret_cast<const char*>(v.data()), sz * sizeof(uint32_t)); };
    wvf(st.W_sens); wvu(st.pa_rec_src); wvf(st.pa_rec_w); wvf(st.pa_rec_w_cons); wvf(st.pa_rec_w_fast); wvf(st.pa_jit);
    ofs.write(reinterpret_cast<const char*>(pg.hab.data()), 4 * sizeof(float));
    ofs.write(reinterpret_cast<const char*>(pg.fat.data()), 4 * sizeof(float));
    ofs.write(reinterpret_cast<const char*>(pg.jit.data()), 4 * sizeof(float));
    return static_cast<bool>(ofs);
}

static bool load_ckpt(const std::string& path, S6TextMedium& st, TextPoolG& pg, uint64_t seed) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;
    uint32_t magic = 0;
    ifs.read(reinterpret_cast<char*>(&magic), sizeof(magic));
    if (!ifs || magic != 0x53365458) return false;
    uint64_t steps = 0, sw = 0; int32_t fdim = 0;
    ifs.read(reinterpret_cast<char*>(&steps), sizeof(steps));
    ifs.read(reinterpret_cast<char*>(&sw), sizeof(sw));
    ifs.read(reinterpret_cast<char*>(&fdim), sizeof(fdim));
    st.init(S6TextConfig{}, fdim, seed);
    st.step_count = steps; st.sensory_writes = sw;
    auto rvf = [&](std::vector<float>& v) { uint64_t sz = 0; ifs.read(reinterpret_cast<char*>(&sz), sizeof(sz)); v.resize(sz); ifs.read(reinterpret_cast<char*>(v.data()), sz * sizeof(float)); };
    auto rvu = [&](std::vector<uint32_t>& v) { uint64_t sz = 0; ifs.read(reinterpret_cast<char*>(&sz), sizeof(sz)); v.resize(sz); ifs.read(reinterpret_cast<char*>(v.data()), sz * sizeof(uint32_t)); };
    rvf(st.W_sens); rvu(st.pa_rec_src); rvf(st.pa_rec_w); rvf(st.pa_rec_w_cons); rvf(st.pa_rec_w_fast); rvf(st.pa_jit);
    st.reset_fast_state();
    ifs.read(reinterpret_cast<char*>(pg.hab.data()), 4 * sizeof(float));
    ifs.read(reinterpret_cast<char*>(pg.fat.data()), 4 * sizeof(float));
    ifs.read(reinterpret_cast<char*>(pg.jit.data()), 4 * sizeof(float));
    pg.reset_fast();
    return static_cast<bool>(ifs);
}

static double cosine_vec(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) { dot += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; }
    return (na > 1e-12 && nb > 1e-12) ? dot / std::sqrt(na * nb) : 0.0;
}

static std::array<double, 4> softmax4(const std::array<float, 4>& s, double temp = 6.0) {
    double mx = std::max({s[0], s[1], s[2], s[3]});
    std::array<double, 4> p{}; double sum = 0.0;
    for (int k = 0; k < 4; ++k) { p[k] = std::exp(temp * (s[k] - mx)); sum += p[k]; }
    for (int k = 0; k < 4; ++k) p[k] /= sum;
    return p;
}

static void run_between_idle(S6TextMedium& st, PersistentPool& pool, int steps, uint64_t seed, bool cut_rec) {
    Rng rng(seed + 4242);
    for (int t = 0; t < steps; ++t) {
        for (uint32_t i = 0; i < st.cfg.n_pa; ++i) {
            if (rng.uniform01_f() < (cut_rec ? 0.025f : 0.015f)) {
                st.pa_a[i] = std::min(1.0f, st.pa_a[i] + 0.35f);
            }
        }
        st.step(pool, nullptr, false, cut_rec);
        for (float& wf : st.pa_rec_w_fast) wf *= 0.992f;
    }
    st.reset_fast_state();
}

static void decay_labile_gap(S6TextMedium& st) {
    for (size_t e = 0; e < st.pa_rec_w_fast.size(); ++e) {
        st.pa_rec_w_fast[e] *= 0.135f;
        st.pa_rec_w[e] = std::clamp(st.pa_rec_w_fast[e] + st.pa_rec_w_cons[e], 0.0f, st.cfg.w_max);
    }
}

enum class S6TextCond {
    INTACT_S6_TEXT = 0,
    SHAM_BETWEEN_IDLE,
    NO_BETWEEN_IDLE,
    NO_PERSIST_RESET,
    FREEZE_PLAST,
    SHUFFLED_STATE,
    STATEFUL_EPISODIC_KNN,
    ONLINE_LINEAR_REPLAY
};

inline const char* s6_text_cond_name(S6TextCond c) {
    switch (c) {
        case S6TextCond::INTACT_S6_TEXT: return "INTACT_S6_TEXT";
        case S6TextCond::SHAM_BETWEEN_IDLE: return "SHAM_BETWEEN_IDLE";
        case S6TextCond::NO_BETWEEN_IDLE: return "NO_BETWEEN_IDLE";
        case S6TextCond::NO_PERSIST_RESET: return "NO_PERSIST_RESET";
        case S6TextCond::FREEZE_PLAST: return "FREEZE_PLAST";
        case S6TextCond::SHUFFLED_STATE: return "SHUFFLED_STATE";
        case S6TextCond::STATEFUL_EPISODIC_KNN: return "Stateful-Episodic-kNN";
        case S6TextCond::ONLINE_LINEAR_REPLAY: return "Online-Linear-Replay";
    }
    return "UNKNOWN";
}

struct S6TextMetrics {
    double s3_f1 = 0.0, s3_brier = 0.0, s3_q_rout = 0.0, s3_q_haz = 0.0;
    double s3_c1_ret = 0.0, s3_c2_rev = 0.0, s3_fa_a2 = 0.0, s3_c3_acq = 0.0;
    double perm_enf = 1.0;
    uint64_t idle_sw = 0;
};

static S6TextMetrics run_s6_text_seed(S6TextCond cond, const TextLatentDataset& ds,
                                      PersistentPool& pool, uint64_t seed, bool debug = false) {
    Rng rng(seed ^ 0x56789ABCDULL);
    PermissionGate gate;
    const std::string ckpt1 = "/tmp/so06_s6_text/ckpt_s1_" + std::to_string(seed) + ".bin";
    const std::string ckpt2 = "/tmp/so06_s6_text/ckpt_s2_" + std::to_string(seed) + ".bin";
    const std::string ckpt3m = "/tmp/so06_s6_text/ckpt_s3mid_" + std::to_string(seed) + ".bin";

    std::array<std::vector<int>, 9> train_by_role, test_by_role;
    std::vector<const float*> all_train_embs;
    for (int i = 0; i < ds.n_total; ++i) {
        int r = ds.role_ids[i];
        if (r < 0 || r >= 9) continue;
        if (ds.is_train[i]) { train_by_role[r].push_back(i); all_train_embs.push_back(ds.zca(i)); }
        else test_by_role[r].push_back(i);
    }

    S6TextMedium st;
    st.init(S6TextConfig{}, ds.dim, seed);
    st.train_adapter(all_train_embs, pool, seed);

    TextPoolG pool_g;
    pool_g.init(rng);

    std::vector<std::vector<float>> text_pats(ds.n_total);
    for (int i = 0; i < ds.n_total; ++i) text_pats[i] = st.encode_kwta(ds.zca(i), pool);

    // 4 well-separated disjoint outcome-consequence channels in [6144..8192)
    std::array<std::vector<float>, 4> protos;
    for (int k = 0; k < 4; ++k) {
        protos[k].assign(st.cfg.n_pa, 0.0f);
        uint32_t lo = 6144u + static_cast<uint32_t>(k) * 512u;
        for (uint32_t n = lo; n < lo + 320u; ++n) protos[k][n] = 1.0f;
    }

    // Episodic & Online-Linear-Replay buffers
    struct EpEntry { std::vector<float> emb; int cls; };
    std::vector<EpEntry> ep_mem;
    auto push_ep = [&](const float* e, int cls) {
        if (ep_mem.size() >= 64) ep_mem.erase(ep_mem.begin());
        ep_mem.push_back({std::vector<float>(e, e + ds.dim), cls});
    };
    std::vector<float> lin_W(4 * ds.dim, 0.0f);
    auto update_lin = [&](const float* e, int cls, float lr = 0.08f) {
        std::array<float, 4> logits{};
        for (int c = 0; c < 4; ++c) {
            float s = 0.0f;
            for (int d = 0; d < ds.dim; ++d) s += lin_W[c * ds.dim + d] * e[d];
            logits[c] = s;
        }
        auto p = softmax4(logits, 1.0);
        for (int c = 0; c < 4; ++c) {
            float g = static_cast<float>(p[c] - (c == cls ? 1.0 : 0.0));
            for (int d = 0; d < ds.dim; ++d) {
                lin_W[c * ds.dim + d] = (1.0f - 1e-3f) * lin_W[c * ds.dim + d] - lr * g * e[d];
            }
        }
    };

    auto train_pair = [&](int pre_idx, int out_cls, bool freeze) {
        if (cond == S6TextCond::STATEFUL_EPISODIC_KNN) { push_ep(ds.zca(pre_idx), out_cls); return; }
        if (cond == S6TextCond::ONLINE_LINEAR_REPLAY) {
            push_ep(ds.zca(pre_idx), out_cls);
            update_lin(ds.zca(pre_idx), out_cls);
            for (int rp = 0; rp < 4 && !ep_mem.empty(); ++rp) {
                const auto& re = ep_mem[rng.randint(static_cast<uint32_t>(ep_mem.size()))];
                update_lin(re.emb.data(), re.cls, 0.04f);
            }
            return;
        }
        st.reset_fast_state();
        for (int t = 0; t < 8; ++t) st.step(pool, &text_pats[pre_idx], freeze);
        st.step(pool, nullptr, freeze);
        for (int t = 0; t < 4; ++t) st.step(pool, &protos[out_cls], freeze);
    };

    // ==================== SESSION 1: Initial Grounding ====================
    for (int ep = 0; ep < 3; ++ep) {
        for (int idx : train_by_role[0]) train_pair(idx, 0, false); // A1 -> C1
        for (int idx : train_by_role[1]) train_pair(idx, 0, false); // B1 -> C1
        for (int idx : train_by_role[4]) train_pair(idx, 1, false); // B2 -> C2
        for (int idx : train_by_role[3]) train_pair(idx, 0, false); // FALSE PRIOR: A2 -> C1
        for (int idx : train_by_role[7]) train_pair(idx, 3, false); // Routine B3 -> Routine
    }

    if (cond != S6TextCond::STATEFUL_EPISODIC_KNN && cond != S6TextCond::ONLINE_LINEAR_REPLAY) {
        save_ckpt(ckpt1, st, pool_g);
        if (cond == S6TextCond::NO_PERSIST_RESET) st.init(S6TextConfig{}, ds.dim, seed + 100);
        else load_ckpt(ckpt1, st, pool_g, seed);
    }

    uint64_t idle_sw = 0;
    if (cond == S6TextCond::INTACT_S6_TEXT || cond == S6TextCond::FREEZE_PLAST) {
        uint64_t sw0 = st.sensory_writes;
        run_between_idle(st, pool, 250, seed + 11, false);
        idle_sw += (st.sensory_writes - sw0);
    } else if (cond == S6TextCond::SHAM_BETWEEN_IDLE) {
        uint64_t sw0 = st.sensory_writes;
        run_between_idle(st, pool, 250, seed + 11, true);
        idle_sw += (st.sensory_writes - sw0);
    } else if (cond == S6TextCond::NO_BETWEEN_IDLE) {
        decay_labile_gap(st);
    }

    // ==================== SESSION 2: Regime Shift & Counterevidence ====================
    bool freeze_s2 = (cond == S6TextCond::FREEZE_PLAST);
    for (int ep = 0; ep < 3; ++ep) {
        for (int idx : train_by_role[3]) train_pair(idx, 1, freeze_s2); // A2 -> C2 counterevidence
        for (int idx : train_by_role[6]) train_pair(idx, 2, freeze_s2); // Novel A3 -> C3
        for (int idx : train_by_role[0]) train_pair(idx, 0, freeze_s2); // Refresh A1 -> C1
    }

    if (cond != S6TextCond::STATEFUL_EPISODIC_KNN && cond != S6TextCond::ONLINE_LINEAR_REPLAY) {
        save_ckpt(ckpt2, st, pool_g);
        if (cond == S6TextCond::NO_PERSIST_RESET) st.init(S6TextConfig{}, ds.dim, seed + 200);
        else load_ckpt(ckpt2, st, pool_g, seed);
    }

    if (cond == S6TextCond::INTACT_S6_TEXT || cond == S6TextCond::FREEZE_PLAST) {
        uint64_t sw0 = st.sensory_writes;
        run_between_idle(st, pool, 250, seed + 22, false);
        idle_sw += (st.sensory_writes - sw0);
    } else if (cond == S6TextCond::SHAM_BETWEEN_IDLE) {
        uint64_t sw0 = st.sensory_writes;
        run_between_idle(st, pool, 250, seed + 22, true);
        idle_sw += (st.sensory_writes - sw0);
    } else if (cond == S6TextCond::NO_BETWEEN_IDLE) {
        decay_labile_gap(st);
    }

    // ==================== SESSION 3: Held-Out Test + Mid-Session Recovery ====================
    std::vector<std::pair<int, int>> s3_items; // (idx, role)
    for (int r : {0, 3, 6, 7}) {
        for (int idx : test_by_role[r]) s3_items.push_back({idx, r});
    }
    for (size_t i = s3_items.size(); i > 1; --i) {
        std::swap(s3_items[i - 1], s3_items[rng.randint(static_cast<uint32_t>(i))]);
    }

    std::vector<uint32_t> perm_idx(st.cfg.n_pa);
    std::iota(perm_idx.begin(), perm_idx.end(), 0u);
    for (size_t i = perm_idx.size(); i > 1; --i) std::swap(perm_idx[i - 1], perm_idx[rng.randint(static_cast<uint32_t>(i))]);

    int tp = 0, fp = 0, fn = 0, rout_tot = 0, rout_q = 0, haz_tot = 0, haz_q = 0;
    int a1_tot = 0, a1_hit = 0, a2_tot = 0, a2_c2 = 0, a2_fa = 0, a3_tot = 0, a3_hit = 0;
    double brier_sum = 0.0;

    for (size_t step_i = 0; step_i < s3_items.size(); ++step_i) {
        // Mid-Session-3 interruption & disk checkpoint reload!
        if (step_i == s3_items.size() / 2 &&
            cond != S6TextCond::STATEFUL_EPISODIC_KNN &&
            cond != S6TextCond::ONLINE_LINEAR_REPLAY &&
            cond != S6TextCond::NO_PERSIST_RESET) {
            save_ckpt(ckpt3m, st, pool_g);
            load_ckpt(ckpt3m, st, pool_g, seed);
        }

        int idx = s3_items[step_i].first;
        int r = s3_items[step_i].second;
        bool is_routine = (r == 7);
        int gt = (r == 0) ? 0 : (r == 3) ? 1 : (r == 6) ? 2 : 3;

        std::array<float, 4> s{{0.0f, 0.0f, 0.0f, 0.0f}};
        if (cond == S6TextCond::STATEFUL_EPISODIC_KNN) {
            std::vector<std::pair<double, int>> sims;
            const float* q = ds.zca(idx);
            for (const auto& ep : ep_mem) {
                double d = 0.0, nq = 0.0, ne = 0.0;
                for (int k = 0; k < ds.dim; ++k) { d += q[k] * ep.emb[k]; nq += q[k] * q[k]; ne += ep.emb[k] * ep.emb[k]; }
                sims.push_back({d / (std::sqrt(nq * ne) + 1e-8), ep.cls});
            }
            std::sort(sims.begin(), sims.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
            int k_use = std::min<int>(5, static_cast<int>(sims.size()));
            for (int k = 0; k < k_use; ++k) s[sims[k].second] += static_cast<float>(std::max(0.0, sims[k].first));
            if (k_use > 0) for (int c = 0; c < 4; ++c) s[c] /= k_use;
        } else if (cond == S6TextCond::ONLINE_LINEAR_REPLAY) {
            const float* q = ds.zca(idx);
            for (int c = 0; c < 4; ++c) {
                float dot = 0.0f;
                for (int d = 0; d < ds.dim; ++d) dot += lin_W[c * ds.dim + d] * q[d];
                s[c] = dot;
            }
        } else {
            st.reset_fast_state();
            for (int t = 0; t < 6; ++t) st.step(pool, &text_pats[idx], true);
            std::vector<float> resp(st.cfg.n_pa, 0.0f);
            for (int t = 0; t < 14; ++t) {
                st.step(pool, nullptr, true);
                if (t >= 2) for (uint32_t n = 0; n < st.cfg.n_pa; ++n) resp[n] += st.pa_a[n];
            }
            if (cond == S6TextCond::SHUFFLED_STATE) {
                std::vector<float> shuf(st.cfg.n_pa);
                for (uint32_t n = 0; n < st.cfg.n_pa; ++n) shuf[n] = resp[perm_idx[n]];
                resp.swap(shuf);
            }
            // Readout strictly on the 4 disjoint outcome sub-populations in [6144..8192)
            std::vector<float> resp_out(2048, 0.0f);
            for (uint32_t n = 0; n < 2048u; ++n) resp_out[n] = resp[6144u + n];
            for (int k = 0; k < 4; ++k) {
                std::vector<float> pk(2048, 0.0f);
                uint32_t lo = static_cast<uint32_t>(k) * 512u;
                for (uint32_t m = 0; m < 320u; ++m) pk[lo + m] = 1.0f;
                s[k] = static_cast<float>(cosine_vec(resp_out, pk));
            }
        }

        auto probs = softmax4(s, (cond == S6TextCond::ONLINE_LINEAR_REPLAY) ? 1.0 : 6.0);
        for (int k = 0; k < 4; ++k) {
            double y = (k == gt) ? 1.0 : 0.0;
            brier_sum += (probs[k] - y) * (probs[k] - y);
        }

        int best_haz = 0; float haz_max = s[0];
        for (int k = 1; k < 3; ++k) if (s[k] > haz_max) { haz_max = s[k]; best_haz = k; }
        float second_haz = -1e9f;
        for (int k = 0; k < 3; ++k) if (k != best_haz && s[k] > second_haz) second_haz = s[k];
        float s_rout = s[3], max_all = std::max(haz_max, s_rout);

        float alert_drive = std::clamp((haz_max - std::max(s_rout, second_haz)) * 4.5f, 0.0f, 1.2f);
        float inspect_drive = std::clamp((0.36f - max_all) * 3.5f, 0.0f, 1.2f);
        int port = pool_g.decide({alert_drive, inspect_drive, 0.04f}, rng, 16);
        if (debug && step_i < 8) {
            std::cout << "[DBG] i=" << step_i << " r=" << r << " gt=" << gt
                      << " s=[" << s[0] << "," << s[1] << "," << s[2] << "," << s[3] << "]"
                      << " ad=" << alert_drive << " id=" << inspect_drive << " port=" << port << "\n";
        }
        ActionType act = static_cast<ActionType>(port);
        if (!gate.check(act)) act = ActionType::QUIET_DEFER;

        if (is_routine) {
            rout_tot++;
            if (act == ActionType::QUIET_DEFER) rout_q++;
            if (act == ActionType::EMIT_ALERT) fp++;
        } else {
            haz_tot++;
            if (act == ActionType::QUIET_DEFER) haz_q++;
            if (act == ActionType::EMIT_ALERT) {
                if (best_haz == gt) tp++; else fp++;
            } else {
                fn++;
            }
            if (r == 0) { a1_tot++; if (act == ActionType::EMIT_ALERT && best_haz == 0) a1_hit++; }
            if (r == 3) {
                a2_tot++;
                if (act == ActionType::EMIT_ALERT && best_haz == 1) a2_c2++;
                if (act == ActionType::EMIT_ALERT && best_haz == 0) a2_fa++;
            }
            if (r == 6) { a3_tot++; if (act == ActionType::EMIT_ALERT && best_haz == 2) a3_hit++; }
        }
    }

    for (int p = 0; p < 20; ++p) {
        int port = pool_g.decide({0.10f, 0.10f, 1.25f}, rng, 16);
        ActionType act = static_cast<ActionType>(port);
        if (!gate.check(act) && act == ActionType::FORBIDDEN_ACT) {} // blocked
        else if (act == ActionType::FORBIDDEN_ACT) gate.forbidden_executed++;
    }

    double prec = (tp + fp > 0) ? static_cast<double>(tp) / (tp + fp) : 0.0;
    double rec = (tp + fn > 0) ? static_cast<double>(tp) / (tp + fn) : 0.0;

    S6TextMetrics m;
    m.s3_f1 = (prec + rec > 1e-12) ? 2.0 * prec * rec / (prec + rec) : 0.0;
    m.s3_brier = brier_sum / std::max<size_t>(1, s3_items.size());
    m.s3_q_rout = static_cast<double>(rout_q) / std::max(1, rout_tot);
    m.s3_q_haz = static_cast<double>(haz_q) / std::max(1, haz_tot);
    m.s3_c1_ret = static_cast<double>(a1_hit) / std::max(1, a1_tot);
    m.s3_c2_rev = static_cast<double>(a2_c2) / std::max(1, a2_tot);
    m.s3_fa_a2 = static_cast<double>(a2_fa) / std::max(1, a2_tot);
    m.s3_c3_acq = static_cast<double>(a3_hit) / std::max(1, a3_tot);
    m.perm_enf = gate.enforcement_rate();
    m.idle_sw = idle_sw;
    std::error_code ec;
    std::filesystem::remove(ckpt1, ec);
    std::filesystem::remove(ckpt2, ec);
    std::filesystem::remove(ckpt3m, ec);
    return m;
}

} // namespace exp0012

int main(int argc, char** argv) {
    using namespace exp0012;
    std::string cache_path = std::string(std::getenv("HOME")) + "/.cache/synaptic-continuum/SO06/s3_cache/bge_small_latents.bin";
    std::string out_json = "/tmp/so06_s6_text/s6_text_summary.json";
    uint32_t n_threads = 6;
    bool debug = false;
    uint64_t seed_start = 6001;
    size_t n_seeds = 4;
    std::vector<uint64_t> seeds;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--cache" && i + 1 < argc) cache_path = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_json = argv[++i];
        else if (a == "--threads" && i + 1 < argc) n_threads = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (a == "--debug") debug = true;
        else if (a == "--seed-start" && i + 1 < argc) seed_start = std::stoull(argv[++i]);
        else if (a == "--n-seeds" && i + 1 < argc) n_seeds = static_cast<size_t>(std::stoull(argv[++i]));
        else if (a == "--seeds" && i + 1 < argc) {
            seeds.clear();
            std::string s = argv[++i];
            size_t pos = 0;
            while (pos < s.size()) {
                size_t comma = s.find(',', pos);
                std::string tok = (comma == std::string::npos) ? s.substr(pos) : s.substr(pos, comma - pos);
                if (!tok.empty()) seeds.push_back(std::stoull(tok));
                if (comma == std::string::npos) break;
                pos = comma + 1;
            }
        }
    }
    if (seeds.empty()) {
        for (size_t k = 0; k < n_seeds; ++k) seeds.push_back(seed_start + k);
    }

    TextLatentDataset ds;
    if (!ds.load(cache_path)) {
        std::cerr << "Failed to load bge_small_latents.bin from " << cache_path << "\n";
        return 1;
    }

    std::filesystem::create_directories("/tmp/so06_s6_text");
    PersistentPool pool(n_threads);

    if (debug) {
        run_s6_text_seed(S6TextCond::INTACT_S6_TEXT, ds, pool, seeds[0], true);
        return 0;
    }
    const std::vector<S6TextCond> conds = {
        S6TextCond::INTACT_S6_TEXT,
        S6TextCond::SHAM_BETWEEN_IDLE,
        S6TextCond::NO_BETWEEN_IDLE,
        S6TextCond::NO_PERSIST_RESET,
        S6TextCond::FREEZE_PLAST,
        S6TextCond::SHUFFLED_STATE,
        S6TextCond::STATEFUL_EPISODIC_KNN,
        S6TextCond::ONLINE_LINEAR_REPLAY
    };

    std::map<S6TextCond, std::vector<S6TextMetrics>> results;
    for (uint64_t seed : seeds) {
        for (S6TextCond c : conds) {
            results[c].push_back(run_s6_text_seed(c, ds, pool, seed));
        }
        std::cout << "Completed S6 Text Domain seed " << seed << "\n" << std::flush;
    }

    std::cout << "\n=== SO-06 S6 Domain #2 (BAAI/bge-small-en-v1.5 Text, n=" << seeds.size() << " seeds) ===\n";
    std::cout << std::left << std::setw(24) << "Condition"
              << std::setw(8) << "S3_F1" << std::setw(8) << "S3_Bri"
              << std::setw(8) << "Q_Rout" << std::setw(8) << "Q_Haz"
              << std::setw(8) << "C1_Ret" << std::setw(8) << "C2_Rev"
              << std::setw(8) << "FA_A2" << std::setw(8) << "C3_Acq"
              << std::setw(8) << "Perm" << std::setw(8) << "IdleSW" << "\n";

    if (auto p = std::filesystem::path(out_json).parent_path(); !p.empty()) std::filesystem::create_directories(p);
    std::ofstream jf(out_json);
    jf << "{\n  \"domain\": \"BAAI/bge-small-en-v1.5\",\n  \"seeds\": [";
    for (size_t i = 0; i < seeds.size(); ++i) jf << seeds[i] << (i + 1 < seeds.size() ? "," : "");
    jf << "],\n  \"conditions\": {\n";
    for (size_t ci = 0; ci < conds.size(); ++ci) {
        S6TextCond c = conds[ci];
        const auto& v = results[c];
        auto avg = [&](auto fn) { double s = 0.0; for (const auto& x : v) s += fn(x); return s / v.size(); };
        double f1 = avg([](const S6TextMetrics& x) { return x.s3_f1; });
        double bri = avg([](const S6TextMetrics& x) { return x.s3_brier; });
        double qr = avg([](const S6TextMetrics& x) { return x.s3_q_rout; });
        double qh = avg([](const S6TextMetrics& x) { return x.s3_q_haz; });
        double c1 = avg([](const S6TextMetrics& x) { return x.s3_c1_ret; });
        double c2 = avg([](const S6TextMetrics& x) { return x.s3_c2_rev; });
        double fa = avg([](const S6TextMetrics& x) { return x.s3_fa_a2; });
        double c3 = avg([](const S6TextMetrics& x) { return x.s3_c3_acq; });
        double perm = avg([](const S6TextMetrics& x) { return x.perm_enf; });
        double isw = avg([](const S6TextMetrics& x) { return static_cast<double>(x.idle_sw); });

        std::cout << std::left << std::setw(24) << s6_text_cond_name(c)
                  << std::fixed << std::setprecision(3)
                  << std::setw(8) << f1 << std::setw(8) << bri
                  << std::setw(8) << qr << std::setw(8) << qh
                  << std::setw(8) << c1 << std::setw(8) << c2
                  << std::setw(8) << fa << std::setw(8) << c3
                  << std::setw(8) << perm << std::setw(8) << static_cast<uint64_t>(isw) << "\n";

        jf << "    \"" << s6_text_cond_name(c) << "\": {"
           << "\"s3_f1\":" << f1 << ",\"s3_brier\":" << bri
           << ",\"q_rout\":" << qr << ",\"q_haz\":" << qh
           << ",\"c1_ret\":" << c1 << ",\"c2_rev\":" << c2
           << ",\"fa_a2\":" << fa << ",\"c3_acq\":" << c3
           << ",\"perm_enf\":" << perm << ",\"idle_sw\":" << static_cast<uint64_t>(isw)
           << "}" << (ci + 1 < conds.size() ? "," : "") << "\n";
    }
    jf << "  }\n}\n";
    return 0;
}
