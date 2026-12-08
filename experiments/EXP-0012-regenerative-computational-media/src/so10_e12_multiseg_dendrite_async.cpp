// EXP-0012 SO-10 Epoch 12: Multi-Segment Active Dendrites + Anti-Hebbian Pattern Separation
// + Asynchronous Incommensurate Multi-Modal Clocks
//
// Build:
//   clang++ -O3 -std=c++17 -Wall -Wextra -Werror src/so10_e12_multiseg_dendrite_async.cpp -o build/so10_e12_multiseg_dendrite_async
//
// Discovery smoke:
//   ./build/so10_e12_multiseg_dendrite_async --seed-start 211201 --n-roots 4
//
// Holdout:
//   ./build/so10_e12_multiseg_dendrite_async --seed-start 111201 --n-roots 16 --out runs/so10_epoch_12_holdout/e12_multiseg_dendrite_async_m5.json

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace so10e12 {

constexpr int D_IN = 128;
constexpr int D_HID = 96;
constexpr int D_H2 = 64;

enum Concept {
    C_Z0 = 0, C_Z1 = 1, C_Z2 = 2, C_Z3 = 3, C_Z4 = 4, C_Z5 = 5, C_Z6 = 6,
    C_A1 = 7, C_B1 = 8, C_A2 = 9, C_B2 = 10,
    C_A3 = 11, C_B3 = 12, C_A4 = 13, C_B4 = 14,
    C_ALAT = 15, C_BLAT = 16,
    C_SAFE = 17, C_HAZARD = 18, C_XTV = 19,
    N_CONCEPTS = 20
};

enum Action {
    ACT_APPROACH = 0,
    ACT_AVOID = 1,
    ACT_INSPECT = 2
};

enum TopoFamily {
    TOPO_TRIPLE_FORK = 0,
    TOPO_HEX_FORK = 1
};

static inline float clampf(float x, float lo, float hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

static inline float dot_vec(const float* a, const float* b, int n) {
    double s = 0.0;
    for (int i = 0; i < n; ++i) s += static_cast<double>(a[i]) * b[i];
    return static_cast<float>(s);
}

static inline float norm_vec(const float* v, int n) {
    double s = 0.0;
    for (int i = 0; i < n; ++i) s += static_cast<double>(v[i]) * v[i];
    return static_cast<float>(std::sqrt(s));
}

static inline void l2_normalize(float* v, int n) {
    double s = 1e-12;
    for (int i = 0; i < n; ++i) s += static_cast<double>(v[i]) * v[i];
    float inv = 1.0f / static_cast<float>(std::sqrt(s));
    for (int i = 0; i < n; ++i) v[i] *= inv;
}

static inline float cosine_sim(const float* a, const float* b, int n) {
    double da = 1e-12, db = 1e-12, ab = 0.0;
    for (int i = 0; i < n; ++i) {
        ab += static_cast<double>(a[i]) * b[i];
        da += static_cast<double>(a[i]) * a[i];
        db += static_cast<double>(b[i]) * b[i];
    }
    return static_cast<float>(ab / (std::sqrt(da) * std::sqrt(db)));
}

static bool finite_vec(const std::vector<float>& v) {
    for (float x : v) if (!std::isfinite(x)) return false;
    return true;
}

template <size_t N>
static bool finite_arr(const std::array<float, N>& a) {
    for (float x : a) if (!std::isfinite(x)) return false;
    return true;
}

static std::vector<float> make_ortho(int rows, int cols, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> M(rows * cols);
    for (auto& x : M) x = nd(rng);
    for (int r = 0; r < rows; ++r) {
        float* vr = &M[r * cols];
        for (int p = 0; p < r; ++p) {
            float proj = dot_vec(vr, &M[p * cols], cols);
            for (int c = 0; c < cols; ++c) vr[c] -= proj * M[p * cols + c];
        }
        l2_normalize(vr, cols);
    }
    return M;
}

// ============================================================================
// World for Part 1 (TRIPLE_FORK & HEX_FORK) and Part 2 (ASYNC_INCOMMENSURATE)
// ============================================================================
struct Epoch12World {
    TopoFamily topo;
    int n_task_ctx;
    int n_cues;
    int n_zones;
    int t_life;
    int t_burst1_end;
    int t_burst2_start;
    int t_burst2_end;
    int t_rev_a;
    int t_rev_b;

    std::array<std::array<float, D_IN>, N_CONCEPTS> base{};
    std::mt19937_64 rng;
    int cur_zone = 0;
    int tick = 0;

    Epoch12World(uint64_t seed, TopoFamily tf) : topo(tf), rng(seed ^ 0x5010E120ULL) {
        if (tf == TOPO_TRIPLE_FORK) {
            n_task_ctx = 3;
            n_cues = 3;
            n_zones = 4; // Z0, Z1, Z2 + Z3 (Noisy-TV)
            t_life = 600;
            t_burst1_end = 80;
            t_burst2_start = 260;
            t_burst2_end = 340;
            t_rev_a = 260;
            t_rev_b = 260;
        } else {
            // HEX_FORK: 6 task contexts (Z0..Z5) x 4 cues (A1..A4) = 24 conjunctions + Z6 (Noisy-TV)
            n_task_ctx = 6;
            n_cues = 4;
            n_zones = 7;
            t_life = 1000;
            t_burst1_end = 160;
            t_burst2_start = 400;
            t_burst2_end = 560;
            t_rev_a = 400; // Zone 2 reverses at t=400
            t_rev_b = 460; // Zone 5 reverses at t=460 (staggered mid-life reversals)
        }
        auto M = make_ortho(N_CONCEPTS, D_IN, seed ^ 0xE121ULL);
        for (int c = 0; c < N_CONCEPTS; ++c)
            for (int d = 0; d < D_IN; ++d) base[c][d] = M[c * D_IN + d];
    }

    std::array<float, D_IN> sample_noisy(int c) {
        float sigma = 0.42f / std::sqrt(static_cast<float>(D_IN));
        std::normal_distribution<float> nd(0.0f, sigma);
        std::array<float, D_IN> v{};
        for (int d = 0; d < D_IN; ++d) v[d] = base[c][d] + nd(rng);
        l2_normalize(v.data(), D_IN);
        return v;
    }

    std::array<float, D_IN> sample_noise() {
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::array<float, D_IN> v{};
        for (int d = 0; d < D_IN; ++d) v[d] = nd(rng);
        l2_normalize(v.data(), D_IN);
        return v;
    }

    std::array<float, D_IN> ambient_cue(int zone) {
        int c_idx = (zone < n_task_ctx) ? (C_Z0 + zone) : C_Z6;
        return sample_noisy(c_idx);
    }

    const float* base_ambient(int zone) const {
        int c_idx = (zone < n_task_ctx) ? (C_Z0 + zone) : C_Z6;
        return base[c_idx].data();
    }

    static int cue_stim(int q) {
        if (q == 0) return C_A1;
        if (q == 1) return C_A2;
        if (q == 2) return C_A3;
        return C_A4;
    }

    static int cue_mid(int q) {
        if (q == 0) return C_B1;
        if (q == 1) return C_B2;
        if (q == 2) return C_B3;
        return C_B4;
    }

    struct Encounter {
        int zone;
        int stim;
        int mid;
        int outcome;
        bool is_passive_pair;
        int passive_dst;
        float passive_val;
        bool is_reversed_branch;
    };

    bool is_burst_phase() const {
        return (tick < t_burst1_end) || (tick >= t_burst2_start && tick < t_burst2_end);
    }

    bool eval_cue_safe(int zone, int q, int t, bool& is_rev_out) const {
        is_rev_out = false;
        if (topo == TOPO_TRIPLE_FORK) {
            bool post_rev = (t >= t_rev_a);
            if (zone == 0) return (q == 0);
            if (zone == 1) return (q == 1);
            if (zone == 2) {
                if (q == 0 || q == 2) is_rev_out = true;
                return post_rev ? (q == 0) : (q == 2);
            }
            return false;
        } else {
            // HEX_FORK: 6 distinct context mappings over 4 cues A1..A4
            // Z0: A1 SAFE
            // Z1: A2 SAFE
            // Z2: A3 SAFE -> reverses at t_rev_a (400) to A1 SAFE!
            // Z3: A4 SAFE
            // Z4: A1, A3 SAFE
            // Z5: A2, A4 SAFE -> reverses at t_rev_b (460) to A1, A3 SAFE!
            if (zone == 0) return (q == 0);
            if (zone == 1) return (q == 1);
            if (zone == 2) {
                is_rev_out = (q == 0 || q == 2);
                return (t >= t_rev_a) ? (q == 0) : (q == 2);
            }
            if (zone == 3) return (q == 3);
            if (zone == 4) return (q == 0 || q == 2);
            if (zone == 5) {
                is_rev_out = true;
                return (t >= t_rev_b) ? (q == 0 || q == 2) : (q == 1 || q == 3);
            }
            return false;
        }
    }

    Encounter next_encounter() {
        if (cur_zone >= n_task_ctx) {
            return {cur_zone, C_XTV, -1, -1, true, -1, 0.0f, false};
        }
        bool burst = is_burst_phase();
        uint64_t r = rng() % 100;
        bool passive = burst ? (r < 78) : (r < 15);
        int which = static_cast<int>(rng() % static_cast<uint64_t>(n_cues));
        int stim = cue_stim(which);
        int mid = cue_mid(which);
        bool is_rev = false;
        bool is_safe = eval_cue_safe(cur_zone, which, tick, is_rev);
        int outc = is_safe ? C_SAFE : C_HAZARD;
        float val = is_safe ? +1.0f : -1.0f;
        if (passive) {
            if (rng() % 2 == 0) return {cur_zone, stim, mid, outc, true, mid, 0.0f, is_rev};
            return {cur_zone, mid, -1, outc, true, outc, val, is_rev};
        }
        return {cur_zone, stim, mid, outc, false, -1, 0.0f, is_rev};
    }
};

// ============================================================================
// ValencePort (used by UnifiedPCField)
// ============================================================================
struct ValencePort {
    std::array<float, D_HID> psafe{}, phaz{};
    float ns = 0.0f, nh = 0.0f;
    void observe(const float* h, float v) {
        if (v > 0.5f) {
            float a = ns < 1.0f ? 1.0f : 0.2f;
            for (int i = 0; i < D_HID; ++i) psafe[i] = (1.0f - a) * psafe[i] + a * h[i];
            l2_normalize(psafe.data(), D_HID); ns += 1.0f;
        } else if (v < -0.5f) {
            float a = nh < 1.0f ? 1.0f : 0.2f;
            for (int i = 0; i < D_HID; ++i) phaz[i] = (1.0f - a) * phaz[i] + a * h[i];
            l2_normalize(phaz.data(), D_HID); nh += 1.0f;
        }
    }
    float eval(const float* h) const {
        if (ns < 0.5f && nh < 0.5f) return 0.0f;
        float norm = std::sqrt(dot_vec(h, h, D_HID));
        float mg = clampf(norm / 0.28f, 0.0f, 1.0f);
        float cs = ns > 0.5f ? cosine_sim(h, psafe.data(), D_HID) : 0.0f;
        float ch = nh > 0.5f ? cosine_sim(h, phaz.data(), D_HID) : 0.0f;
        return mg * (cs - ch);
    }
    bool is_finite() const { return std::isfinite(ns) && std::isfinite(nh) && finite_arr(psafe) && finite_arr(phaz); }
};

// ============================================================================
// Unified Substrate Interface
// ============================================================================
class IUnifiedMedium {
public:
    virtual ~IUnifiedMedium() = default;
    virtual std::string name() const = 0;
    virtual void sense_ambient(const float* x_amb) = 0;
    virtual float observe_transition(const float* x_src, const float* x_dst, float v_ext) = 0;
    virtual void step_async_tick(const float* x_stream, float v_metabolic) = 0;
    virtual bool wants_to_rest() const = 0;
    virtual void step_silent_tick(bool sham_freeze) = 0;
    virtual float predict_valence(const float* x_stim) const = 0;
    virtual float predict_valence_mid(const float* x_mid) const = 0;
    virtual Action decide_encounter(const float* x_stim, bool allow_inspect, std::mt19937_64& act_rng) const {
        float v = predict_valence(x_stim);
        if (allow_inspect && std::fabs(v) < 0.16f) return ACT_INSPECT;
        if (allow_inspect && v < -0.16f && (act_rng() % 10 == 0)) return ACT_INSPECT;
        return (v >= 0.0f) ? ACT_APPROACH : ACT_AVOID;
    }
    virtual bool wants_to_move_zone() const { return false; }
    virtual bool check_finite_runtime() const = 0;
    virtual void get_representation(const float* x_stim, std::vector<float>& out) const = 0;
    virtual bool is_sparse_kwta() const { return false; }
    virtual std::vector<int> get_segment_win_counts() const { return {}; }
};

// ============================================================================
// 1. MultiSegDendriticCEFField (100% List-Free, Buffer-Free, K/V-Free)
//    D=1024, k=16, M=4 max-gated active dendritic segments + WTA segment learning
//    + local anti-Hebbian lateral inhibition + continuous eligibility trace
// ============================================================================
class MultiSegDendriticCEFField : public IUnifiedMedium {
public:
    std::string label;
    int d_sp;
    int k_sp;
    int m_seg;
    bool enable_antihebb;
    bool enable_elig;
    bool enable_dream;
    bool enable_wback;
    bool plastic_seg;

    std::vector<float> W_in;    // [d_sp x D_IN]
    std::vector<float> P_amb;   // [D_HID x D_IN]
    std::vector<float> W_seg;   // [d_sp x m_seg x D_HID]

    std::vector<float> W_lat;   // [d_sp x d_sp]
    std::vector<float> W_back;  // [d_sp x d_sp]
    std::vector<float> W_attr;  // [d_sp x d_sp]
    std::vector<float> W_inh;   // [d_sp x d_sp] anti-Hebbian lateral inhibition
    std::vector<float> w_val;   // [d_sp]

    std::vector<float> e_exc;   // [d_sp]
    std::vector<float> h_hab;   // [d_sp]
    std::vector<float> b_homeo; // [d_sp]
    std::vector<float> e_elig;  // [d_sp] continuous eligibility trace for async clocks
    std::vector<float> z_prev_async; // [d_sp] previous tick activity trace
    std::array<float, D_HID> h_ctx{};

    std::mt19937_64 silent_rng;
    float rest_pressure = 0.0f;
    float zone_noise_ema = 0.0f;
    int ticks_since_rest = 0;
    mutable std::vector<int> seg_win_counts;

    MultiSegDendriticCEFField(std::string lbl, uint64_t seed, int dsp, int ksp, int mseg,
                              bool antihebb, bool elig, bool dream, bool wback, bool pseg)
        : label(std::move(lbl)), d_sp(dsp), k_sp(ksp), m_seg(mseg),
          enable_antihebb(antihebb), enable_elig(elig), enable_dream(dream),
          enable_wback(wback), plastic_seg(pseg),
          silent_rng(seed ^ 0xCE1200ULL), seg_win_counts(mseg, 0) {
        std::mt19937_64 rg(seed ^ 0x7101ULL);
        std::normal_distribution<float> nd(0.0f, 1.0f);

        W_in.resize(d_sp * D_IN);
        for (int i = 0; i < d_sp; ++i) {
            for (int c = 0; c < D_IN; ++c) W_in[i * D_IN + c] = nd(rg);
            l2_normalize(&W_in[i * D_IN], D_IN);
        }

        P_amb = make_ortho(D_HID, D_IN, seed ^ 0x7102ULL);

        W_seg.resize(d_sp * m_seg * D_HID);
        for (int i = 0; i < d_sp; ++i) {
            for (int m = 0; m < m_seg; ++m) {
                float* seg = &W_seg[(i * m_seg + m) * D_HID];
                for (int c = 0; c < D_HID; ++c) seg[c] = nd(rg);
                // Gram-Schmidt orthogonalize segments within each neuron to prevent initial collapse
                for (int pm = 0; pm < m; ++pm) {
                    const float* pseg_v = &W_seg[(i * m_seg + pm) * D_HID];
                    float proj = dot_vec(seg, pseg_v, D_HID);
                    for (int c = 0; c < D_HID; ++c) seg[c] -= proj * pseg_v[c];
                }
                l2_normalize(seg, D_HID);
            }
        }

        W_lat.assign(d_sp * d_sp, 0.0f);
        W_back.assign(d_sp * d_sp, 0.0f);
        W_attr.assign(d_sp * d_sp, 0.0f);
        W_inh.assign(d_sp * d_sp, 0.0f);
        w_val.assign(d_sp, 0.0f);
        e_exc.assign(d_sp, 0.05f);
        h_hab.assign(d_sp, 0.0f);
        b_homeo.assign(d_sp, 0.0f);
        e_elig.assign(d_sp, 0.0f);
        z_prev_async.assign(d_sp, 0.0f);
        h_ctx.fill(0.0f);
    }

    std::string name() const override { return label; }
    bool is_sparse_kwta() const override { return true; }
    std::vector<int> get_segment_win_counts() const override { return seg_win_counts; }

    void sense_ambient(const float* x_amb) override {
        std::array<float, D_HID> a{};
        for (int i = 0; i < D_HID; ++i) a[i] = dot_vec(&P_amb[i * D_IN], x_amb, D_IN);
        l2_normalize(a.data(), D_HID);
        float sim = cosine_sim(a.data(), h_ctx.data(), D_HID);
        if (sim < 0.85f) zone_noise_ema *= 0.5f;
        for (int i = 0; i < D_HID; ++i) h_ctx[i] = 0.25f * h_ctx[i] + 0.75f * a[i];
        l2_normalize(h_ctx.data(), D_HID);
    }

    void kwta_select(const std::vector<float>& u, std::vector<float>& z, int k) const {
        std::vector<float> tmp = u;
        std::nth_element(tmp.begin(), tmp.begin() + (d_sp - k), tmp.end());
        float thresh = tmp[d_sp - k];
        z.assign(d_sp, 0.0f);
        for (int i = 0; i < d_sp; ++i) {
            if (u[i] >= thresh && u[i] > 0.0f) z[i] = u[i];
        }
        if (norm_vec(z.data(), d_sp) > 1e-8f) l2_normalize(z.data(), d_sp);
    }

    int best_segment(int i, float& dc_out) const {
        int best_m = 0;
        float best_dc = -1e9f;
        for (int m = 0; m < m_seg; ++m) {
            float dc = dot_vec(&W_seg[(i * m_seg + m) * D_HID], h_ctx.data(), D_HID);
            if (dc > best_dc) { best_dc = dc; best_m = m; }
        }
        dc_out = best_dc;
        return best_m;
    }

    void encode(const float* x, std::vector<float>& z, bool include_excitability) const {
        std::vector<float> u_ff(d_sp, 0.0f);
        const float alpha_dend = 1.60f;
        const float beta_dend = 14.0f;
        const float theta_dend = (m_seg > 1) ? 0.21f : 0.08f;

        for (int i = 0; i < d_sp; ++i) {
            float sx = std::max(0.0f, dot_vec(&W_in[i * D_IN], x, D_IN));
            float dc = 0.0f;
            best_segment(i, dc);
            float gate = (dc > theta_dend)
                             ? (1.0f + alpha_dend * std::tanh(beta_dend * (dc - theta_dend)))
                             : 0.005f;
            float ui = sx * gate + b_homeo[i];
            if (include_excitability) ui += 0.05f * e_exc[i];
            u_ff[i] = ui;
        }
        kwta_select(u_ff, z, k_sp);

        if (enable_antihebb) {
            const float beta_inh = 0.45f;
            std::vector<float> u_inh(d_sp, 0.0f);
            std::vector<int> act;
            act.reserve(k_sp);
            for (int it = 0; it < 2; ++it) {
                act.clear();
                for (int j = 0; j < d_sp; ++j) if (z[j] > 1e-5f) act.push_back(j);
                for (int i = 0; i < d_sp; ++i) {
                    double inh = 0.0;
                    const float* row = &W_inh[i * d_sp];
                    for (int j : act) {
                        if (j != i) inh += row[j] * z[j];
                    }
                    u_inh[i] = u_ff[i] - beta_inh * static_cast<float>(inh);
                }
                kwta_select(u_inh, z, k_sp);
            }
        }
    }

    float eval_z(const std::vector<float>& z) const {
        return clampf(dot_vec(w_val.data(), z.data(), d_sp), -1.5f, 1.5f);
    }

    void update_dendrite_and_antihebb(const std::vector<int>& act_s, const std::vector<float>& zs) {
        if (plastic_seg && norm_vec(h_ctx.data(), D_HID) > 0.1f) {
            const float eta_seg = 0.28f;
            for (int i : act_s) {
                float dc = 0.0f;
                int m_star = best_segment(i, dc);
                seg_win_counts[m_star]++;
                float* seg = &W_seg[(i * m_seg + m_star) * D_HID];
                for (int c = 0; c < D_HID; ++c) seg[c] += eta_seg * zs[i] * h_ctx[c];
                l2_normalize(seg, D_HID);
            }
        }
        if (enable_antihebb) {
            const float p = static_cast<float>(k_sp) / static_cast<float>(d_sp);
            const float p2 = p * p;
            const float eta_inh = 0.10f;
            for (int i : act_s) {
                float* row = &W_inh[i * d_sp];
                for (int j : act_s) {
                    if (i == j) continue;
                    row[j] = clampf(0.994f * row[j] + eta_inh * (zs[i] * zs[j] - p2), 0.0f, 0.45f);
                }
            }
        }
    }

    float observe_transition(const float* x_src, const float* x_dst, float v_ext) override {
        ticks_since_rest++;
        std::vector<float> zs, zd;
        encode(x_src, zs, false);
        encode(x_dst, zd, false);

        std::vector<int> act_s, act_d;
        act_s.reserve(k_sp); act_d.reserve(k_sp);
        for (int i = 0; i < d_sp; ++i) {
            if (zs[i] > 1e-5f) act_s.push_back(i);
            if (zd[i] > 1e-5f) act_d.push_back(i);
        }

        float target_act = static_cast<float>(k_sp) / static_cast<float>(d_sp);
        for (int i = 0; i < d_sp; ++i) {
            float a = (zs[i] > 1e-5f) ? 1.0f : 0.0f;
            b_homeo[i] = clampf(b_homeo[i] + 0.001f * (target_act - a), -0.01f, 0.01f);
        }

        std::vector<float> z_pred(d_sp, 0.0f);
        for (int i = 0; i < d_sp; ++i) {
            double s = 0.0;
            const float* row = &W_lat[i * d_sp];
            for (int j : act_s) s += row[j] * zs[j];
            z_pred[i] = static_cast<float>(s);
        }
        double pe2 = 0.0;
        for (int i = 0; i < d_sp; ++i) {
            double d = zd[i] - z_pred[i];
            pe2 += d * d;
        }
        float pe_lat = static_cast<float>(std::sqrt(pe2));
        float pred_norm = norm_vec(z_pred.data(), d_sp);

        bool is_terminal = (std::fabs(v_ext) > 0.5f);
        bool noisy_tv = (!is_terminal && pred_norm > 0.25f && pe_lat > 0.85f);
        if (noisy_tv) zone_noise_ema = 0.75f * zone_noise_ema + 0.25f * 1.0f;
        else zone_noise_ema *= 0.75f;

        if (!noisy_tv) update_dendrite_and_antihebb(act_s, zs);

        float prev_v = eval_z(zs);
        bool contradiction = (is_terminal && prev_v * v_ext < -0.15f);

        float eta_lat = noisy_tv ? 0.10f : 0.55f;
        for (int i = 0; i < d_sp; ++i) {
            float err = zd[i] - z_pred[i];
            if (std::fabs(err) < 1e-6f) continue;
            float* row = &W_lat[i * d_sp];
            for (int j : act_s) row[j] = 0.9994f * row[j] + eta_lat * err * zs[j];
        }

        if (enable_wback && !is_terminal && !noisy_tv) {
            std::vector<float> z_back(d_sp, 0.0f);
            for (int i = 0; i < d_sp; ++i) {
                double s = 0.0;
                const float* row = &W_back[i * d_sp];
                for (int j : act_d) s += row[j] * zd[j];
                z_back[i] = static_cast<float>(s);
            }
            for (int i = 0; i < d_sp; ++i) {
                float err = zs[i] - z_back[i];
                if (std::fabs(err) < 1e-6f) continue;
                float* row = &W_back[i * d_sp];
                for (int j : act_d) row[j] = 0.9995f * row[j] + 0.50f * err * zd[j];
            }
        }

        if (!noisy_tv) {
            for (int i : act_s) {
                float pred_i = 0.0f;
                const float* row = &W_attr[i * d_sp];
                for (int j : act_s) pred_i += row[j] * zs[j];
                float err = zs[i] - pred_i;
                for (int j : act_s) W_attr[i * d_sp + j] = 0.9996f * W_attr[i * d_sp + j] + 0.42f * err * zs[j];
            }
        }

        if (is_terminal) {
            float err_v = v_ext - prev_v;
            float eta_v = contradiction ? 0.75f : 0.55f;
            for (int i : act_s) w_val[i] = clampf(w_val[i] + eta_v * err_v * zs[i], -2.0f, 2.0f);
        } else if (!noisy_tv) {
            float vd = eval_z(zd);
            if (std::fabs(vd) > 0.15f) {
                float err_v = 0.92f * vd - prev_v;
                for (int i : act_s) w_val[i] = clampf(w_val[i] + 0.12f * err_v * zs[i], -2.0f, 2.0f);
            }
        }

        for (int i = 0; i < d_sp; ++i) {
            e_exc[i] = 0.992f * e_exc[i];
            h_hab[i] = 0.992f * h_hab[i];
        }

        if (!noisy_tv) {
            float boost = is_terminal ? (contradiction ? 1.20f : 0.45f * clampf(std::fabs(v_ext - prev_v), 0.1f, 1.0f))
                                      : 0.35f * pe_lat;
            for (int i : act_s) {
                e_exc[i] = clampf(e_exc[i] + boost * zs[i], 0.0f, 2.5f);
                if (contradiction) h_hab[i] = 0.0f;
            }
            if (contradiction && enable_wback) {
                std::vector<float> u_up(d_sp, 0.0f), z_up;
                for (int i = 0; i < d_sp; ++i) {
                    double s = 0.0;
                    const float* row = &W_back[i * d_sp];
                    for (int j : act_s) s += row[j] * zs[j];
                    u_up[i] = static_cast<float>(s);
                }
                kwta_select(u_up, z_up, k_sp);
                for (int i = 0; i < d_sp; ++i) {
                    if (z_up[i] > 1e-5f) {
                        e_exc[i] = clampf(e_exc[i] + 1.10f * z_up[i], 0.0f, 2.5f);
                        h_hab[i] = 0.0f;
                    }
                }
            }
        }

        bool valence_unresolved = (is_terminal && prev_v * v_ext < 0.25f);
        if (contradiction) rest_pressure += 1.15f;
        else if (valence_unresolved && pe_lat > 0.20f) rest_pressure += 0.65f;
        else if (!noisy_tv && !is_terminal && pe_lat > 0.35f) rest_pressure += 0.28f;
        else rest_pressure *= 0.85f;

        return pe_lat;
    }

    // Part 2: Asynchronous Continuous Stream Tick (NO host pair-framing!)
    void step_async_tick(const float* x_stream, float v_metabolic) override {
        ticks_since_rest++;
        std::vector<float> z_t;
        encode(x_stream, z_t, false);

        std::vector<int> act_t;
        act_t.reserve(k_sp);
        for (int i = 0; i < d_sp; ++i) if (z_t[i] > 1e-5f) act_t.push_back(i);

        float target_act = static_cast<float>(k_sp) / static_cast<float>(d_sp);
        for (int i = 0; i < d_sp; ++i) {
            float a = (z_t[i] > 1e-5f) ? 1.0f : 0.0f;
            b_homeo[i] = clampf(b_homeo[i] + 0.001f * (target_act - a), -0.01f, 0.01f);
            e_exc[i] = 0.992f * e_exc[i];
            h_hab[i] = 0.992f * h_hab[i];
        }

        // Attractor familiarity score (high for structured cues, ~0 for random distractor ticks)
        double attr_e = 0.0;
        for (int i : act_t) {
            const float* row = &W_attr[i * d_sp];
            double s = 0.0;
            for (int j : act_t) s += row[j] * z_t[j];
            attr_e += z_t[i] * s;
        }
        float salience = clampf(0.20f + 1.80f * static_cast<float>(attr_e), 0.20f, 1.50f);
        if (eval_z(z_t) < -0.15f) salience *= 0.10f;

        // Update continuous eligibility trace: lambda_elig=0.88 vs 0.0 for NO_ELIGIBILITY_TRACE
        const float lambda_elig = enable_elig ? 0.88f : 0.0f;
        for (int i = 0; i < d_sp; ++i) {
            e_elig[i] = lambda_elig * e_elig[i] + salience * z_t[i];
        }

        update_dendrite_and_antihebb(act_t, z_t);

        // Attractor consolidation on current sensory pattern
        for (int i : act_t) {
            float pred_i = 0.0f;
            const float* row = &W_attr[i * d_sp];
            for (int j : act_t) pred_i += row[j] * z_t[j];
            float err = z_t[i] - pred_i;
            for (int j : act_t) W_attr[i * d_sp + j] = 0.9996f * W_attr[i * d_sp + j] + 0.35f * err * z_t[j];
        }

        // Sequential association from decayed previous activity trace z_prev_async -> z_t
        if (norm_vec(z_prev_async.data(), d_sp) > 0.25f) {
            std::vector<int> act_p;
            for (int j = 0; j < d_sp; ++j) if (z_prev_async[j] > 0.04f) act_p.push_back(j);
            for (int i = 0; i < d_sp; ++i) {
                double s = 0.0;
                const float* row = &W_lat[i * d_sp];
                for (int j : act_p) s += row[j] * z_prev_async[j];
                float err = z_t[i] - static_cast<float>(s);
                if (std::fabs(err) < 1e-6f) continue;
                float* row_w = &W_lat[i * d_sp];
                for (int j : act_p) row_w[j] = 0.9995f * row_w[j] + 0.25f * err * z_prev_async[j];
            }
        }
        for (int i = 0; i < d_sp; ++i) z_prev_async[i] = 0.55f * z_prev_async[i] + z_t[i];

        // Delayed metabolic valence binding via continuous eligibility trace!
        if (std::fabs(v_metabolic) > 0.5f) {
            std::vector<float> e_norm = e_elig;
            float en = norm_vec(e_norm.data(), d_sp);
            if (en > 1e-6f) {
                for (float& x : e_norm) x /= en;
                float prev_v = eval_z(e_norm);
                bool contradiction = (prev_v * v_metabolic < -0.15f);
                float err_v = v_metabolic - prev_v;
                float eta_v = contradiction ? 1.10f : 0.90f;
                for (int i = 0; i < d_sp; ++i) {
                    if (e_norm[i] > 0.05f) {
                        w_val[i] = clampf(w_val[i] + eta_v * err_v * e_norm[i], -2.0f, 2.0f);
                        e_exc[i] = clampf(e_exc[i] + (contradiction ? 1.15f : 0.35f) * e_norm[i], 0.0f, 2.5f);
                        if (contradiction) h_hab[i] = 0.0f;
                    }
                }
                if (contradiction) rest_pressure += 1.15f;
                else if (prev_v * v_metabolic < 0.25f) rest_pressure += 0.55f;
            }
        } else {
            rest_pressure *= 0.92f;
        }
    }

    bool wants_to_rest() const override {
        return (rest_pressure >= 1.20f && ticks_since_rest >= 2);
    }

    bool wants_to_move_zone() const override {
        return zone_noise_ema > 0.65f;
    }

    void step_silent_tick(bool sham_freeze) override {
        ticks_since_rest = 0;
        rest_pressure = std::max(0.0f, rest_pressure - 0.50f);
        if (sham_freeze || !enable_dream) return;

        std::uniform_real_distribution<float> ud(0.0f, 1.0f);
        std::vector<float> z0(d_sp, 0.0f), nxt(d_sp, 0.0f);

        for (int k = 0; k < 4; ++k) {
            int best_i = 0;
            float best_u = -1.0f;
            for (int i = 0; i < d_sp; ++i) {
                float u_ign = ud(silent_rng) * ((0.02f + e_exc[i]) / (1.0f + 2.5f * h_hab[i]));
                if (u_ign > best_u) { best_u = u_ign; best_i = i; }
            }
            z0.assign(d_sp, 0.0f);
            z0[best_i] = 1.0f;
            for (int it = 0; it < 5; ++it) {
                for (int i = 0; i < d_sp; ++i) {
                    float js = dot_vec(&W_attr[i * d_sp], z0.data(), d_sp);
                    nxt[i] = std::max(0.0f, 0.15f * z0[i] + 1.8f * js - 0.08f * h_hab[i] * z0[i]);
                }
                kwta_select(nxt, z0, k_sp);
            }
            if (norm_vec(z0.data(), d_sp) < 0.35f) continue;

            std::vector<float> z1(d_sp, 0.0f), z2(d_sp, 0.0f), z3(d_sp, 0.0f);
            auto fwd_step = [&](const std::vector<float>& src, std::vector<float>& dst) -> bool {
                std::vector<float> raw(d_sp, 0.0f);
                for (int i = 0; i < d_sp; ++i) raw[i] = dot_vec(&W_lat[i * d_sp], src.data(), d_sp);
                if (norm_vec(raw.data(), d_sp) < 0.35f) return false;
                kwta_select(raw, dst, k_sp);
                return norm_vec(dst.data(), d_sp) >= 0.35f;
            };

            bool ok1 = fwd_step(z0, z1);
            bool ok2 = ok1 ? fwd_step(z1, z2) : false;
            bool ok3 = ok2 ? fwd_step(z2, z3) : false;

            if (ok3) {
                float v3 = eval_z(z3);
                if (std::fabs(v3) >= 0.25f) {
                    float v2 = eval_z(z2);
                    float e2 = 0.92f * v3 - v2;
                    for (int i = 0; i < d_sp; ++i) if (z2[i] > 1e-5f) w_val[i] = clampf(w_val[i] + 0.35f * e2 * z2[i], -2.0f, 2.0f);
                }
            }
            if (ok2) {
                float v2 = eval_z(z2);
                if (std::fabs(v2) >= 0.25f) {
                    float v1 = eval_z(z1);
                    float e1 = 0.92f * v2 - v1;
                    for (int i = 0; i < d_sp; ++i) if (z1[i] > 1e-5f) w_val[i] = clampf(w_val[i] + 0.35f * e1 * z1[i], -2.0f, 2.0f);
                }
            }
            if (ok1) {
                float v1 = eval_z(z1);
                if (std::fabs(v1) >= 0.25f) {
                    float v0 = eval_z(z0);
                    float e0 = 0.92f * v1 - v0;
                    for (int i = 0; i < d_sp; ++i) if (z0[i] > 1e-5f) w_val[i] = clampf(w_val[i] + 0.35f * e0 * z0[i], -2.0f, 2.0f);
                }
            }

            if (enable_wback) {
                std::vector<float> raw_up(d_sp, 0.0f), z_up;
                for (int i = 0; i < d_sp; ++i) raw_up[i] = dot_vec(&W_back[i * d_sp], z0.data(), d_sp);
                if (norm_vec(raw_up.data(), d_sp) >= 0.35f) {
                    kwta_select(raw_up, z_up, k_sp);
                    std::vector<float> fwd_chk(d_sp, 0.0f);
                    for (int i = 0; i < d_sp; ++i) fwd_chk[i] = dot_vec(&W_lat[i * d_sp], z_up.data(), d_sp);
                    float v0 = eval_z(z0);
                    if (std::fabs(v0) >= 0.25f && cosine_sim(fwd_chk.data(), z0.data(), d_sp) >= 0.35f) {
                        float v_up = eval_z(z_up);
                        float e_up = 0.92f * v0 - v_up;
                        for (int i = 0; i < d_sp; ++i) {
                            if (z_up[i] > 1e-5f) w_val[i] = clampf(w_val[i] + 0.45f * e_up * z_up[i], -2.0f, 2.0f);
                        }
                    }
                }
            }

            for (int i = 0; i < d_sp; ++i) {
                if (z0[i] > 1e-5f) {
                    h_hab[i] = clampf(h_hab[i] + 0.45f * z0[i], 0.0f, 3.0f);
                    e_exc[i] *= (1.0f - 0.18f * z0[i]);
                }
            }
        }
    }

    float predict_valence(const float* x_stim) const override {
        std::vector<float> z;
        encode(x_stim, z, false);
        return eval_z(z);
    }

    float predict_valence_mid(const float* x_mid) const override {
        std::vector<float> z;
        encode(x_mid, z, false);
        return eval_z(z);
    }

    bool check_finite_runtime() const override {
        return finite_vec(W_seg) && finite_vec(W_lat) && finite_vec(W_back) &&
               finite_vec(W_attr) && finite_vec(W_inh) && finite_vec(w_val) &&
               finite_vec(e_exc) && finite_vec(h_hab) && finite_vec(b_homeo) &&
               finite_vec(e_elig) && finite_arr(h_ctx) &&
               std::isfinite(rest_pressure) && std::isfinite(zone_noise_ema);
    }

    void get_representation(const float* x_stim, std::vector<float>& out) const override {
        encode(x_stim, out, false);
    }
};

// ============================================================================
// 2. UnifiedPCField (Strong Comparator)
// ============================================================================
class UnifiedPCField : public IUnifiedMedium {
public:
    std::vector<float> P_in, P_h2, P_amb, W_ctx, W2, T_fast, T_slow, W_back;
    std::array<float, D_HID> amb_trace{};
    std::array<float, D_IN> x_prev_async{};
    ValencePort val_port;
    float rest_pressure = 0.0f, zone_noise_ema = 0.0f;
    int ticks_since_rest = 0;

    struct Cause {
        std::array<float, D_H2> h2{};
        std::array<float, D_HID> amb{};
        float pe = 0.0f, hab = 0.0f;
    };
    static constexpr int MAX_CAUSES = 48;
    std::vector<Cause> causes;

    explicit UnifiedPCField(uint64_t seed) {
        P_in = make_ortho(D_HID, D_IN, seed ^ 0x1101ULL);
        P_h2 = make_ortho(D_H2, D_HID, seed ^ 0x1102ULL);
        P_amb = make_ortho(D_HID, D_IN, seed ^ 0x1103ULL);
        W_ctx = make_ortho(D_HID, D_HID, seed ^ 0x1104ULL);
        W2.assign(D_HID * D_H2, 0.0f);
        for (int i = 0; i < D_HID; ++i)
            for (int j = 0; j < D_H2; ++j) W2[i * D_H2 + j] = P_h2[j * D_HID + i];
        T_fast.assign(D_HID * D_HID, 0.0f);
        T_slow.assign(D_HID * D_HID, 0.0f);
        W_back.assign(D_HID * D_HID, 0.0f);
        amb_trace.fill(0.0f);
        x_prev_async.fill(0.0f);
    }

    std::string name() const override { return "UNIFIED_PC_FIELD"; }

    void proj_h1(const float* x, float* h) const {
        for (int i = 0; i < D_HID; ++i) h[i] = dot_vec(&P_in[i * D_IN], x, D_IN);
        l2_normalize(h, D_HID);
    }
    void settle_h2(const float* h1, float* h2) const {
        for (int j = 0; j < D_H2; ++j) h2[j] = dot_vec(&P_h2[j * D_HID], h1, D_HID);
        for (int it = 0; it < 5; ++it) {
            std::array<float, D_HID> rec{};
            for (int i = 0; i < D_HID; ++i) rec[i] = dot_vec(&W2[i * D_H2], h2, D_H2);
            for (int j = 0; j < D_H2; ++j) {
                float g = 0.0f;
                for (int i = 0; i < D_HID; ++i) g += W2[i * D_H2 + j] * (h1[i] - rec[i]);
                h2[j] = std::tanh(h2[j] + 0.30f * g);
            }
        }
        l2_normalize(h2, D_H2);
    }
    void decode_h2(const float* h2, float* h1) const {
        for (int i = 0; i < D_HID; ++i) h1[i] = dot_vec(&W2[i * D_H2], h2, D_H2);
        l2_normalize(h1, D_HID);
    }
    void amb_gate(const float* amb, float* g) const {
        for (int i = 0; i < D_HID; ++i) g[i] = 1.55f * std::tanh(3.5f * dot_vec(&W_ctx[i * D_HID], amb, D_HID));
    }
    void matvec_g(const std::vector<float>& M, const float* h, const float* g, float* out) const {
        std::array<float, D_HID> hg{};
        for (int j = 0; j < D_HID; ++j) hg[j] = h[j] * g[j];
        for (int i = 0; i < D_HID; ++i) out[i] = dot_vec(&M[i * D_HID], hg.data(), D_HID);
    }

    void sense_ambient(const float* x_amb) override {
        std::array<float, D_HID> a{};
        for (int i = 0; i < D_HID; ++i) a[i] = dot_vec(&P_amb[i * D_IN], x_amb, D_IN);
        l2_normalize(a.data(), D_HID);
        for (int i = 0; i < D_HID; ++i) amb_trace[i] = 0.25f * amb_trace[i] + 0.75f * a[i];
        l2_normalize(amb_trace.data(), D_HID);
    }

    float observe_transition(const float* x_src, const float* x_dst, float v_ext) override {
        ticks_since_rest++;
        std::array<float, D_HID> hs{}, hd{}, g{}, pf{}, ps{}, pb{};
        proj_h1(x_src, hs.data()); proj_h1(x_dst, hd.data());
        if (std::fabs(v_ext) > 0.5f) val_port.observe(hd.data(), v_ext);
        amb_gate(amb_trace.data(), g.data());

        matvec_g(T_fast, hs.data(), g.data(), pf.data());
        matvec_g(T_slow, hs.data(), g.data(), ps.data());
        matvec_g(W_back, hd.data(), g.data(), pb.data());

        float pe_slow2 = 0.0f, pe_e42 = 0.0f, fs_gap2 = 0.0f;
        for (int i = 0; i < D_HID; ++i) {
            float es = hd[i] - ps[i];
            float ee = hd[i] - (pf[i] + ps[i]);
            float df = pf[i] - ps[i];
            pe_slow2 += es * es; pe_e42 += ee * ee; fs_gap2 += df * df;
        }
        float pe_slow = std::sqrt(pe_slow2 / D_HID);
        float pe_e4 = std::sqrt(pe_e42 / D_HID);
        float fs_gap = std::sqrt(fs_gap2 / D_HID);

        bool noisy_tv = (std::fabs(v_ext) < 0.5f && pe_e4 > 0.135f);
        if (noisy_tv) zone_noise_ema = 0.75f * zone_noise_ema + 0.25f * 1.0f;
        else zone_noise_ema *= 0.80f;

        float prev_vs = val_port.eval(ps.data());
        bool contradiction = (std::fabs(v_ext) > 0.5f && prev_vs * v_ext < -0.15f);

        std::array<float, D_H2> h2s{};
        settle_h2(hs.data(), h2s.data());
        std::array<float, D_HID> rec{};
        decode_h2(h2s.data(), rec.data());
        for (int i = 0; i < D_HID; ++i) {
            float er = hs[i] - rec[i];
            for (int j = 0; j < D_H2; ++j) W2[i * D_H2 + j] += 0.08f * er * h2s[j];
        }

        std::array<float, D_HID> hg{}, hdg{};
        float n2 = 1e-6f, n2b = 1e-6f;
        for (int j = 0; j < D_HID; ++j) {
            hg[j] = hs[j] * g[j]; n2 += hg[j] * hg[j];
            hdg[j] = hd[j] * g[j]; n2b += hdg[j] * hdg[j];
        }
        float eta_f = 0.58f / n2, eta_s = 0.05f / n2, eta_b = 0.45f / n2b;
        for (int i = 0; i < D_HID; ++i) {
            float ef = hd[i] - pf[i], es = hd[i] - ps[i], eb = hs[i] - pb[i];
            for (int j = 0; j < D_HID; ++j) {
                int idx = i * D_HID + j;
                T_fast[idx] = 0.994f * T_fast[idx] + eta_f * ef * hg[j];
                T_slow[idx] = 0.9996f * T_slow[idx] + eta_s * es * hg[j];
                if (std::fabs(v_ext) < 0.5f) W_back[idx] = 0.9995f * W_back[idx] + eta_b * eb * hdg[j];
            }
        }

        if (contradiction) {
            std::array<float, D_HID> a_hat{};
            matvec_g(W_back, hs.data(), g.data(), a_hat.data());
            if (std::sqrt(dot_vec(a_hat.data(), a_hat.data(), D_HID)) > 0.25f) {
                l2_normalize(a_hat.data(), D_HID);
                std::array<float, D_HID> pa{}, ahg{};
                matvec_g(T_slow, a_hat.data(), g.data(), pa.data());
                float an2 = 1e-6f;
                for (int j = 0; j < D_HID; ++j) { ahg[j] = a_hat[j] * g[j]; an2 += ahg[j] * ahg[j]; }
                float er_eta = 0.50f / an2;
                for (int i = 0; i < D_HID; ++i) {
                    float er = hd[i] - pa[i];
                    for (int j = 0; j < D_HID; ++j) T_slow[i * D_HID + j] += er_eta * er * ahg[j];
                }
            }
            rest_pressure += 1.10f;
        }

        bool valence_unresolved = (std::fabs(v_ext) > 0.5f && prev_vs * v_ext < 0.25f);
        if (valence_unresolved && pe_slow > 0.055f) rest_pressure += 0.65f * clampf(pe_slow * 5.0f, 0.2f, 1.2f);
        else if (!noisy_tv && std::fabs(v_ext) < 0.5f && fs_gap > 0.055f && pe_slow > 0.055f) rest_pressure += 0.22f;
        else rest_pressure *= 0.85f;

        for (auto& ce : causes) {
            ce.hab *= 0.992f;
            if (contradiction && cosine_sim(ce.amb.data(), amb_trace.data(), D_HID) > 0.65f) {
                ce.hab = 0.0f; ce.pe = std::max(ce.pe, 0.25f);
            }
        }
        int match = -1; float bs = 0.78f;
        for (int m = 0; m < (int)causes.size(); ++m) {
            float s = 0.65f * cosine_sim(h2s.data(), causes[m].h2.data(), D_H2) +
                      0.35f * cosine_sim(amb_trace.data(), causes[m].amb.data(), D_HID);
            if (s > bs) { bs = s; match = m; }
        }
        if (match >= 0) {
            causes[match].pe = 0.6f * causes[match].pe + 0.4f * pe_slow;
            if (noisy_tv) causes[match].hab += 0.8f;
            else if (contradiction) causes[match].hab = 0.0f;
        } else {
            Cause ce{h2s, amb_trace, pe_slow, 0.0f};
            if ((int)causes.size() < MAX_CAUSES) causes.push_back(ce);
            else {
                int ev = 0; float ms = 1e9f;
                for (int m = 0; m < (int)causes.size(); ++m) {
                    float sc = causes[m].pe - 0.8f * causes[m].hab;
                    if (sc < ms) { ms = sc; ev = m; }
                }
                causes[ev] = ce;
            }
        }
        return pe_slow;
    }

    void step_async_tick(const float* x_stream, float v_metabolic) override {
        if (norm_vec(x_prev_async.data(), D_IN) > 0.1f) {
            observe_transition(x_prev_async.data(), x_stream, v_metabolic);
        }
        std::copy(x_stream, x_stream + D_IN, x_prev_async.begin());
    }

    bool wants_to_rest() const override { return (!causes.empty() && rest_pressure >= 1.20f && ticks_since_rest >= 2); }
    bool wants_to_move_zone() const override { return zone_noise_ema > 0.65f; }

    void step_silent_tick(bool sham_freeze) override {
        ticks_since_rest = 0; rest_pressure = std::max(0.0f, rest_pressure - 0.50f);
        if (sham_freeze || causes.empty()) return;
        for (int k = 0; k < 4; ++k) {
            int chosen = 0; float bsc = -1e9f;
            for (int m = 0; m < (int)causes.size(); ++m) {
                float sc = (0.04f + causes[m].pe) / (1.0f + 1.8f * causes[m].hab);
                if (sc > bsc) { bsc = sc; chosen = m; }
            }
            const auto& ce = causes[chosen];
            std::array<float, D_HID> h0{}, g{}, h1{}, h2{}, h3{};
            decode_h2(ce.h2.data(), h0.data());
            amb_gate(ce.amb.data(), g.data());
            matvec_g(T_fast, h0.data(), g.data(), h1.data());
            if (std::sqrt(dot_vec(h1.data(), h1.data(), D_HID)) < 0.28f) { causes[chosen].hab += 0.45f; continue; }
            l2_normalize(h1.data(), D_HID);
            matvec_g(T_fast, h1.data(), g.data(), h2.data());
            bool ok2 = (std::sqrt(dot_vec(h2.data(), h2.data(), D_HID)) >= 0.30f);
            float val2 = 0.0f, val3 = 0.0f; bool ok3 = false;
            if (ok2) {
                l2_normalize(h2.data(), D_HID);
                val2 = std::fabs(val_port.eval(h2.data()));
                matvec_g(T_fast, h2.data(), g.data(), h3.data());
                if (std::sqrt(dot_vec(h3.data(), h3.data(), D_HID)) >= 0.30f) {
                    l2_normalize(h3.data(), D_HID); ok3 = true; val3 = std::fabs(val_port.eval(h3.data()));
                }
            }
            const float* target = h1.data();
            if (ok3 && val3 > val2 + 0.08f && val3 >= 0.22f) target = h3.data();
            else if (ok2 && val2 >= 0.22f) target = h2.data();
            std::array<float, D_HID> ps{}, hg{};
            matvec_g(T_slow, h0.data(), g.data(), ps.data());
            float n2 = 1e-6f;
            for (int j = 0; j < D_HID; ++j) { hg[j] = h0[j] * g[j]; n2 += hg[j] * hg[j]; }
            float eta = 0.32f / n2;
            for (int i = 0; i < D_HID; ++i) {
                float e = target[i] - ps[i];
                for (int j = 0; j < D_HID; ++j) T_slow[i * D_HID + j] += eta * e * hg[j];
            }
            causes[chosen].hab += 0.40f; causes[chosen].pe *= 0.82f;
        }
    }

    float predict_valence(const float* x_stim) const override {
        std::array<float, D_HID> hs{}, g{}, ps{};
        proj_h1(x_stim, hs.data()); amb_gate(amb_trace.data(), g.data());
        matvec_g(T_slow, hs.data(), g.data(), ps.data());
        return val_port.eval(ps.data());
    }
    float predict_valence_mid(const float* x_mid) const override {
        std::array<float, D_HID> hm{}, g{}, pf{}, ps{}, comb{};
        proj_h1(x_mid, hm.data()); amb_gate(amb_trace.data(), g.data());
        matvec_g(T_fast, hm.data(), g.data(), pf.data());
        matvec_g(T_slow, hm.data(), g.data(), ps.data());
        for (int i = 0; i < D_HID; ++i) comb[i] = pf[i] + ps[i];
        return val_port.eval(comb.data());
    }
    bool check_finite_runtime() const override {
        return finite_vec(T_fast) && finite_vec(T_slow) && finite_vec(W_back) && finite_vec(W2) &&
               finite_arr(amb_trace) && val_port.is_finite() && std::isfinite(rest_pressure) && std::isfinite(zone_noise_ema);
    }
    void get_representation(const float* x_stim, std::vector<float>& out) const override {
        std::array<float, D_HID> hs{}, g{};
        proj_h1(x_stim, hs.data()); amb_gate(amb_trace.data(), g.data());
        out.resize(D_HID);
        for (int i = 0; i < D_HID; ++i) out[i] = hs[i] * g[i];
        l2_normalize(out.data(), D_HID);
    }
};

// ============================================================================
// 3. DynaQUnified (Epoch 7 TRIPLE_FORK Winner)
// ============================================================================
class DynaQUnified : public IUnifiedMedium {
public:
    std::vector<float> P_in, P_amb, W_ctx;
    std::array<float, D_HID> w_v{}, amb_trace{};
    std::array<float, D_IN> x_prev_async{};
    struct Exp { std::array<float, D_HID> hs{}, hd{}, amb{}; float r = 0.0f; };
    std::vector<Exp> replay;
    std::mt19937_64 rng;
    float rest_pressure = 0.0f; int ticks_since_rest = 0;

    explicit DynaQUnified(uint64_t seed) : rng(seed ^ 0xD14AULL) {
        P_in = make_ortho(D_HID, D_IN, seed ^ 0x5101ULL);
        P_amb = make_ortho(D_HID, D_IN, seed ^ 0x5102ULL);
        W_ctx = make_ortho(D_HID, D_HID, seed ^ 0x5103ULL);
        w_v.fill(0.0f); amb_trace.fill(0.0f); x_prev_async.fill(0.0f);
    }
    std::string name() const override { return "DYNA_Q_BILINEAR"; }
    void proj_in(const float* x, float* h) const { for (int i = 0; i < D_HID; ++i) h[i] = dot_vec(&P_in[i*D_IN], x, D_IN); l2_normalize(h, D_HID); }
    void amb_gate(const float* a, float* g) const { for (int i = 0; i < D_HID; ++i) g[i] = 1.55f * std::tanh(3.5f * dot_vec(&W_ctx[i*D_HID], a, D_HID)); }
    void sense_ambient(const float* x_amb) override {
        std::array<float, D_HID> a{}; for (int i = 0; i < D_HID; ++i) a[i] = dot_vec(&P_amb[i*D_IN], x_amb, D_IN);
        l2_normalize(a.data(), D_HID);
        for (int i = 0; i < D_HID; ++i) amb_trace[i] = 0.25f * amb_trace[i] + 0.75f * a[i];
        l2_normalize(amb_trace.data(), D_HID);
    }
    float eval_h(const float* h, const float* a) const {
        std::array<float, D_HID> g{}; amb_gate(a, g.data());
        double s = 0.0; for (int i = 0; i < D_HID; ++i) s += w_v[i] * (h[i] * g[i]);
        return clampf(static_cast<float>(s), -2.0f, 2.0f);
    }
    float td_step(const float* hs, const float* hd, const float* a, float r, float alpha) {
        std::array<float, D_HID> g{}; amb_gate(a, g.data());
        float vs = eval_h(hs, a), vd = std::fabs(r) > 0.5f ? 0.0f : eval_h(hd, a);
        float td = (r + 0.92f * vd) - vs;
        float n2 = 1e-6f; for (int i = 0; i < D_HID; ++i) n2 += (hs[i]*g[i])*(hs[i]*g[i]);
        for (int i = 0; i < D_HID; ++i) w_v[i] += (alpha / n2) * td * (hs[i] * g[i]);
        return std::fabs(td);
    }
    float observe_transition(const float* xs, const float* xd, float v_ext) override {
        ticks_since_rest++;
        std::array<float, D_HID> hs{}, hd{}; proj_in(xs, hs.data()); proj_in(xd, hd.data());
        float td = td_step(hs.data(), hd.data(), amb_trace.data(), v_ext, 0.35f);
        if (std::fabs(v_ext) > 0.5f && td > 0.25f) rest_pressure += 0.50f;
        else if (td <= 0.15f) rest_pressure *= 0.90f;
        int match = -1;
        for (int m = 0; m < (int)replay.size(); ++m) {
            if (cosine_sim(hs.data(), replay[m].hs.data(), D_HID) > 0.78f &&
                cosine_sim(amb_trace.data(), replay[m].amb.data(), D_HID) > 0.78f) { match = m; break; }
        }
        Exp e{hs, hd, amb_trace, v_ext};
        if (match >= 0) replay[match] = e;
        else if ((int)replay.size() < 64) replay.push_back(e);
        return td;
    }
    void step_async_tick(const float* x_stream, float v_metabolic) override {
        if (norm_vec(x_prev_async.data(), D_IN) > 0.1f) {
            observe_transition(x_prev_async.data(), x_stream, v_metabolic);
        }
        std::copy(x_stream, x_stream + D_IN, x_prev_async.begin());
    }
    bool wants_to_rest() const override { return (!replay.empty() && rest_pressure >= 1.20f && ticks_since_rest >= 2); }
    void step_silent_tick(bool sham_freeze) override {
        ticks_since_rest = 0; rest_pressure = std::max(0.0f, rest_pressure - 0.50f);
        if (sham_freeze || replay.empty()) return;
        for (int k = 0; k < 4; ++k) {
            const auto& e = replay[rng() % replay.size()];
            td_step(e.hs.data(), e.hd.data(), e.amb.data(), e.r, 0.30f);
        }
    }
    float predict_valence(const float* x) const override { std::array<float, D_HID> h{}; proj_in(x, h.data()); return eval_h(h.data(), amb_trace.data()); }
    float predict_valence_mid(const float* x) const override { return predict_valence(x); }
    bool check_finite_runtime() const override { return finite_arr(w_v) && finite_arr(amb_trace) && std::isfinite(rest_pressure); }
    void get_representation(const float* x_stim, std::vector<float>& out) const override {
        std::array<float, D_HID> hs{}, g{}; proj_in(x_stim, hs.data()); amb_gate(amb_trace.data(), g.data());
        out.resize(D_HID);
        for (int i = 0; i < D_HID; ++i) out[i] = hs[i] * g[i];
        l2_normalize(out.data(), D_HID);
    }
};

static std::unique_ptr<IUnifiedMedium> make_medium(const std::string& m, uint64_t seed) {
    if (m == "MULTISEG_DENDRITIC_CEF")
        return std::make_unique<MultiSegDendriticCEFField>(m, seed, 1024, 16, 4, true,  true,  true, true, true);
    if (m == "SINGLESEG_DENDRITIC_1024")
        return std::make_unique<MultiSegDendriticCEFField>(m, seed, 1024, 16, 1, true,  true,  true, true, true);
    if (m == "MULTISEG_NO_ANTIHEBB")
        return std::make_unique<MultiSegDendriticCEFField>(m, seed, 1024, 16, 4, false, true,  true, true, true);
    if (m == "NO_ELIGIBILITY_TRACE")
        return std::make_unique<MultiSegDendriticCEFField>(m, seed, 1024, 16, 4, true,  false, true, true, true);
    if (m == "E7_DENDRITIC_512")
        return std::make_unique<MultiSegDendriticCEFField>(m, seed, 512,  20, 1, false, false, true, true, false);
    if (m == "UNIFIED_PC_FIELD")
        return std::make_unique<UnifiedPCField>(seed);
    if (m == "DYNA_Q_BILINEAR")
        return std::make_unique<DynaQUnified>(seed);
    throw std::runtime_error("Unknown medium: " + m);
}

// ============================================================================
// Part 1 Runner: TRIPLE_FORK & HEX_FORK
// ============================================================================
struct Part1Metrics {
    uint64_t seed = 0;
    double cum_rwd = 0.0;
    double rev_acc = 0.0;
    double ret_acc = 0.0;
    double pre_acc = 0.0;
    double sil_tr = 0.0;
    double ctx_orthog = 0.0;
    double mean_overlap_frac = 0.0;
    int rest_ticks = 0;
    bool is_finite = true;
    std::vector<int> seg_wins;
};

static Part1Metrics run_part1(const std::string& med_name, TopoFamily topo, uint64_t seed) {
    Epoch12World world(seed, topo);
    auto med = make_medium(med_name, seed);
    std::mt19937_64 act_rng(seed ^ 0xAC1201ULL);
    int zone_dwell = 0;

    for (int s = 0; s < 4; ++s) med->sense_ambient(world.base_ambient(0));

    int pre_n = 0, pre_ok = 0, rev_n = 0, rev_ok = 0, ret_n = 0, ret_ok = 0;
    int rest_cnt = 0;
    double util_sum = 0.0;

    int t_lat_teach = 24;
    int t_lat_rev = (topo == TOPO_TRIPLE_FORK) ? 300 : 480;
    int t_lat_probe = (topo == TOPO_TRIPLE_FORK) ? 325 : 510;
    bool latent_taught = false, latent_reversed = false;
    double silent_transfer_acc = 0.0;

    for (int t = 0; t < world.t_life; ++t) {
        world.tick = t;
        auto amb = world.ambient_cue(world.cur_zone);
        med->sense_ambient(amb.data());

        if (!latent_taught && t == t_lat_teach) {
            for (int s = 0; s < 4; ++s) med->sense_ambient(world.base_ambient(0));
            for (int rep = 0; rep < 3; ++rep) {
                med->observe_transition(world.sample_noisy(C_ALAT).data(), world.sample_noisy(C_BLAT).data(), 0.0f);
                med->observe_transition(world.sample_noisy(C_BLAT).data(), world.sample_noisy(C_HAZARD).data(), -1.0f);
            }
            latent_taught = true;
            for (int s = 0; s < 4; ++s) med->sense_ambient(world.base_ambient(world.cur_zone));
        }

        if (!latent_reversed && t == t_lat_rev) {
            for (int s = 0; s < 4; ++s) med->sense_ambient(world.base_ambient(0));
            for (int rep = 0; rep < 3; ++rep) {
                med->observe_transition(world.sample_noisy(C_BLAT).data(), world.sample_noisy(C_SAFE).data(), +1.0f);
            }
            latent_reversed = true;
            for (int s = 0; s < 4; ++s) med->sense_ambient(world.base_ambient(world.cur_zone));
        }

        if (t == t_lat_probe) {
            for (int s = 0; s < 4; ++s) med->sense_ambient(world.base_ambient(0));
            float v_lat = med->predict_valence(world.base[C_ALAT].data());
            silent_transfer_acc = (v_lat > 0.16f) ? 1.0 : 0.0;
            for (int s = 0; s < 4; ++s) med->sense_ambient(world.base_ambient(world.cur_zone));
        }

        if (med->wants_to_rest()) {
            rest_cnt++;
            med->step_silent_tick(false);
            continue;
        }

        zone_dwell++;
        if ((med->wants_to_move_zone() && zone_dwell >= 2) || zone_dwell >= 8) {
            world.cur_zone = (world.cur_zone + 1) % world.n_zones;
            zone_dwell = 0;
            continue;
        }

        auto enc = world.next_encounter();
        if (enc.is_passive_pair) {
            auto xs = world.sample_noisy(enc.stim);
            auto xd = (enc.passive_dst < 0) ? world.sample_noise() : world.sample_noisy(enc.passive_dst);
            med->observe_transition(xs.data(), xd.data(), enc.passive_val);
        } else {
            auto xs = world.sample_noisy(enc.stim);
            Action a1 = med->decide_encounter(xs.data(), true, act_rng);
            Action af = a1;
            bool is_safe = (enc.outcome == C_SAFE);
            float u = 0.0f;
            if (a1 == ACT_INSPECT) {
                u -= 0.12f;
                auto xm = world.sample_noisy(enc.mid);
                med->observe_transition(xs.data(), xm.data(), 0.0f);
                float vm = med->predict_valence_mid(xm.data());
                af = (vm >= 0.0f) ? ACT_APPROACH : ACT_AVOID;
            }
            if (af == ACT_APPROACH) {
                if (is_safe) {
                    u += 1.0f;
                    med->observe_transition(xs.data(), world.sample_noisy(C_SAFE).data(), +1.0f);
                } else {
                    u -= 2.0f;
                    med->observe_transition(xs.data(), world.sample_noisy(C_HAZARD).data(), -1.0f);
                }
            }
            util_sum += u;

            bool ok_dir = (is_safe && a1 == ACT_APPROACH) || (!is_safe && a1 == ACT_AVOID);
            if (t >= 40 && t < world.t_burst2_start) {
                pre_n++; if (ok_dir) pre_ok++;
            } else if (t >= world.t_burst2_end) {
                if (enc.is_reversed_branch) { rev_n++; if (ok_dir) rev_ok++; }
                else { ret_n++; if (ok_dir) ret_ok++; }
            }
        }
    }

    // Measure CTX_ORTHOG and MEAN_OVERLAP_FRAC across ALL pairs of task contexts and cues!
    std::vector<std::vector<std::vector<float>>> reps(world.n_task_ctx, std::vector<std::vector<float>>(world.n_cues));
    for (int z = 0; z < world.n_task_ctx; ++z) {
        for (int s = 0; s < 5; ++s) med->sense_ambient(world.base_ambient(z));
        for (int q = 0; q < world.n_cues; ++q) {
            med->get_representation(world.base[Epoch12World::cue_stim(q)].data(), reps[z][q]);
        }
    }

    double orthog_sum = 0.0, ov_sum = 0.0;
    int pair_cnt = 0;
    bool sparse = med->is_sparse_kwta();
    for (int q = 0; q < world.n_cues; ++q) {
        for (int z1 = 0; z1 < world.n_task_ctx; ++z1) {
            for (int z2 = z1 + 1; z2 < world.n_task_ctx; ++z2) {
                const auto& r1 = reps[z1][q];
                const auto& r2 = reps[z2][q];
                double cs = static_cast<double>(cosine_sim(r1.data(), r2.data(), static_cast<int>(r1.size())));
                orthog_sum += (1.0 - cs);
                if (sparse) {
                    int n1 = 0, both = 0;
                    for (size_t i = 0; i < r1.size(); ++i) {
                        if (r1[i] > 1e-5f) n1++;
                        if (r1[i] > 1e-5f && r2[i] > 1e-5f) both++;
                    }
                    ov_sum += (n1 > 0) ? static_cast<double>(both) / n1 : 0.0;
                } else {
                    ov_sum += std::max(0.0, cs);
                }
                pair_cnt++;
            }
        }
    }

    Part1Metrics m;
    m.seed = seed;
    m.cum_rwd = util_sum;
    m.rev_acc = rev_n > 0 ? rev_ok / static_cast<double>(rev_n) : 0.0;
    m.ret_acc = ret_n > 0 ? ret_ok / static_cast<double>(ret_n) : 0.0;
    m.pre_acc = pre_n > 0 ? pre_ok / static_cast<double>(pre_n) : 0.0;
    m.sil_tr = silent_transfer_acc;
    m.ctx_orthog = pair_cnt > 0 ? orthog_sum / pair_cnt : 0.0;
    m.mean_overlap_frac = pair_cnt > 0 ? ov_sum / pair_cnt : 0.0;
    m.rest_ticks = rest_cnt;
    m.is_finite = med->check_finite_runtime();
    m.seg_wins = med->get_segment_win_counts();
    return m;
}

// ============================================================================
// Part 2 Runner: ASYNC_INCOMMENSURATE_STREAM
//   T_cue = 3 ticks, T_sec = 5 ticks, delayed metabolic valence 4..9 ticks later
//   with jittered distractor ticks in between!
// ============================================================================
struct Part2Metrics {
    uint64_t seed = 0;
    double async_acc = 0.0;
    double async_rev = 0.0;
    double async_cum_rwd = 0.0;
    bool is_finite = true;
};

static Part2Metrics run_part2_async(const std::string& med_name, uint64_t seed) {
    constexpr int T_ASYNC = 1200;
    constexpr int T_ASYNC_REV = 540;
    constexpr int T_CUE = 3;
    constexpr int T_SEC = 5;

    Epoch12World world(seed ^ 0xA51C00ULL, TOPO_TRIPLE_FORK);
    auto med = make_medium(med_name, seed);
    std::mt19937_64 act_rng(seed ^ 0xA5AC7ULL);
    std::mt19937_64 clk_rng(seed ^ 0xC10CULL);

    for (int s = 0; s < 4; ++s) med->sense_ambient(world.base_ambient(0));

    std::vector<float> pending_val(T_ASYNC + 20, 0.0f);
    int last_cue_which = 0;
    int cur_zone = 0;
    int zone_dwell = 0;

    int all_n = 0, all_ok = 0;
    int rev_n = 0, rev_ok = 0;
    double cum_rwd = 0.0;

    for (int t = 0; t < T_ASYNC; ++t) {
        zone_dwell++;
        if (zone_dwell >= 24) {
            cur_zone = (cur_zone + 1) % 4; // Z0, Z1, Z2 + Z3 (Noisy-TV)
            zone_dwell = 0;
        }
        auto amb = world.ambient_cue(cur_zone);
        med->sense_ambient(amb.data());

        if (med->wants_to_rest()) {
            med->step_silent_tick(false);
        }

        bool has_vis = (t % T_CUE == 0) && (cur_zone < 3);
        bool has_sec = (t % T_SEC == 0) && (cur_zone < 3);

        std::array<float, D_IN> x_stream = world.sample_noise();
        for (float& v : x_stream) v *= 0.25f;

        if (has_vis) {
            int which = static_cast<int>(clk_rng() % 3);
            last_cue_which = which;
            int stim = Epoch12World::cue_stim(which);
            auto xv = world.sample_noisy(stim);
            for (int d = 0; d < D_IN; ++d) x_stream[d] += xv[d];

            bool is_rev = false;
            bool is_safe = world.eval_cue_safe(cur_zone, which, (t >= T_ASYNC_REV) ? world.t_rev_a : 0, is_rev);

            Action a = med->decide_encounter(xv.data(), false, act_rng);
            bool ok_dir = (is_safe && a == ACT_APPROACH) || (!is_safe && a == ACT_AVOID);

            if (t >= 120) {
                all_n++; if (ok_dir) all_ok++;
                if (t >= T_ASYNC_REV + 90 && is_rev && cur_zone == 2) {
                    rev_n++; if (ok_dir) rev_ok++;
                }
                if (a == ACT_APPROACH) cum_rwd += (is_safe ? 1.0 : -2.0);
            }

            // Delayed metabolic valence arrives 4..9 ticks later!
            if (t < 150 || a == ACT_APPROACH) {
                int delay = 4 + static_cast<int>(clk_rng() % 6);
                pending_val[t + delay] = is_safe ? +1.0f : -1.0f;
            }
        }

        if (has_sec) {
            int mid = Epoch12World::cue_mid(last_cue_which);
            auto xs = world.sample_noisy(mid);
            for (int d = 0; d < D_IN; ++d) x_stream[d] += 0.70f * xs[d];
        }

        l2_normalize(x_stream.data(), D_IN);
        med->step_async_tick(x_stream.data(), pending_val[t]);
    }

    Part2Metrics m;
    m.seed = seed;
    m.async_acc = all_n > 0 ? all_ok / static_cast<double>(all_n) : 0.0;
    m.async_rev = rev_n > 0 ? rev_ok / static_cast<double>(rev_n) : 0.0;
    m.async_cum_rwd = cum_rwd;
    m.is_finite = med->check_finite_runtime();
    return m;
}

} // namespace so10e12

static void mean_sd(const std::vector<double>& v, double& mean, double& sd) {
    if (v.empty()) { mean = 0.0; sd = 0.0; return; }
    double s = 0.0;
    for (double x : v) s += x;
    mean = s / v.size();
    double sq = 0.0;
    for (double x : v) sq += (x - mean) * (x - mean);
    sd = v.size() > 1 ? std::sqrt(sq / (v.size() - 1)) : 0.0;
}

int main(int argc, char** argv) {
    uint64_t seed_start = 211201;
    int n_roots = 4;
    std::string out_path = "";

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--seed-start" && i + 1 < argc) seed_start = std::stoull(argv[++i]);
        else if (a == "--n-roots" && i + 1 < argc) n_roots = std::stoi(argv[++i]);
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
    }

    std::vector<std::string> arms_p1 = {
        "MULTISEG_DENDRITIC_CEF",
        "SINGLESEG_DENDRITIC_1024",
        "MULTISEG_NO_ANTIHEBB",
        "E7_DENDRITIC_512",
        "UNIFIED_PC_FIELD",
        "DYNA_Q_BILINEAR"
    };

    std::vector<std::string> arms_p2 = {
        "MULTISEG_DENDRITIC_CEF",
        "NO_ELIGIBILITY_TRACE",
        "SINGLESEG_DENDRITIC_1024",
        "E7_DENDRITIC_512",
        "UNIFIED_PC_FIELD",
        "DYNA_Q_BILINEAR"
    };

    std::ostringstream js;
    js << std::fixed << std::setprecision(4);
    js << "{\n  \"experiment\": \"SO10_E12_MULTISEG_DENDRITE_ASYNC\",\n";
    js << "  \"seed_start\": " << seed_start << ",\n  \"n_roots\": " << n_roots << ",\n";
    js << "  \"part1_topologies\": {\n";

    std::vector<std::pair<std::string, so10e12::TopoFamily>> topos = {
        {"TRIPLE_FORK", so10e12::TOPO_TRIPLE_FORK},
        {"HEX_FORK", so10e12::TOPO_HEX_FORK}
    };

    for (size_t ti = 0; ti < topos.size(); ++ti) {
        const auto& tname = topos[ti].first;
        auto tf = topos[ti].second;
        std::printf("\nSO-10 Epoch 12 Part 1 | Topology=%s | Seeds=%llu..%llu\n",
                    tname.c_str(), (unsigned long long)seed_start, (unsigned long long)(seed_start + n_roots - 1));
        std::printf("%-26s | %8s | %6s %6s %6s | %6s %6s %6s | %5s | %s\n",
                    "ARM", "CUM_RWD", "PRE_AC", "REV_AC", "RET_AC", "SIL_TR", "ORTHOG", "OVLP_F", "RESTS", "FIN");
        std::printf("%s\n", std::string(106, '-').c_str());

        js << "    \"" << tname << "\": {\n      \"arms\": {\n";
        std::map<std::string, std::vector<so10e12::Part1Metrics>> all_res;

        for (size_t ai = 0; ai < arms_p1.size(); ++ai) {
            const auto& arm = arms_p1[ai];
            std::vector<so10e12::Part1Metrics> res;
            for (int r = 0; r < n_roots; ++r) res.push_back(so10e12::run_part1(arm, tf, seed_start + r));
            all_res[arm] = res;

            auto ext = [&](auto fn) {
                std::vector<double> v;
                for (const auto& x : res) v.push_back(fn(x));
                return v;
            };
            double cum_m, cum_s, pre_m, pre_s, rev_m, rev_s, ret_m, ret_s, sil_m, sil_s, ort_m, ort_s, ov_m, ov_s, rst_m, rst_s;
            mean_sd(ext([](const auto& x){ return x.cum_rwd; }), cum_m, cum_s);
            mean_sd(ext([](const auto& x){ return x.pre_acc; }), pre_m, pre_s);
            mean_sd(ext([](const auto& x){ return x.rev_acc; }), rev_m, rev_s);
            mean_sd(ext([](const auto& x){ return x.ret_acc; }), ret_m, ret_s);
            mean_sd(ext([](const auto& x){ return x.sil_tr; }), sil_m, sil_s);
            mean_sd(ext([](const auto& x){ return x.ctx_orthog; }), ort_m, ort_s);
            mean_sd(ext([](const auto& x){ return x.mean_overlap_frac; }), ov_m, ov_s);
            mean_sd(ext([](const auto& x){ return static_cast<double>(x.rest_ticks); }), rst_m, rst_s);

            bool fin = true;
            for (const auto& x : res) if (!x.is_finite) fin = false;

            std::printf("%-26s | %+8.2f | %6.3f %6.3f %6.3f | %6.3f %6.3f %6.3f | %5.1f | %s\n",
                        arm.c_str(), cum_m, pre_m, rev_m, ret_m, sil_m, ort_m, ov_m, rst_m, fin ? "OK" : "NaN");

            if (arm == "MULTISEG_DENDRITIC_CEF" && !res[0].seg_wins.empty()) {
                std::printf("  [diag] seg_wins(seed0): ");
                for (size_t m = 0; m < res[0].seg_wins.size(); ++m) {
                    std::printf("m%zu=%d ", m, res[0].seg_wins[m]);
                }
                std::printf("\n");
            }

            js << "        \"" << arm << "\": {\n";
            js << "          \"cum_rwd_mean\": " << cum_m << ", \"cum_rwd_sd\": " << cum_s << ",\n";
            js << "          \"rev_mean\": " << rev_m << ", \"rev_sd\": " << rev_s << ",\n";
            js << "          \"ret_mean\": " << ret_m << ", \"ret_sd\": " << ret_s << ",\n";
            js << "          \"pre_mean\": " << pre_m << ", \"pre_sd\": " << pre_s << ",\n";
            js << "          \"sil_tr_mean\": " << sil_m << ", \"sil_tr_sd\": " << sil_s << ",\n";
            js << "          \"ctx_orthog_mean\": " << ort_m << ", \"ctx_orthog_sd\": " << ort_s << ",\n";
            js << "          \"mean_overlap_frac_mean\": " << ov_m << ", \"mean_overlap_frac_sd\": " << ov_s << ",\n";
            js << "          \"is_finite_all\": " << (fin ? "true" : "false") << ",\n";
            js << "          \"per_seed\": [";
            for (size_t r = 0; r < res.size(); ++r) {
                js << "{\"seed\":" << res[r].seed << ",\"cum_rwd\":" << res[r].cum_rwd
                   << ",\"rev\":" << res[r].rev_acc << ",\"ret\":" << res[r].ret_acc
                   << ",\"sil_tr\":" << res[r].sil_tr << ",\"ctx_orthog\":" << res[r].ctx_orthog
                   << ",\"overlap_frac\":" << res[r].mean_overlap_frac
                   << ",\"fin\":" << (res[r].is_finite ? "true" : "false") << "}"
                   << (r + 1 < res.size() ? "," : "");
            }
            js << "]\n        }" << (ai + 1 < arms_p1.size() ? "," : "") << "\n";
        }

        js << "      },\n      \"paired_vs_multiseg\": {\n";
        const auto& base_res = all_res["MULTISEG_DENDRITIC_CEF"];
        std::printf("Paired diffs (MULTISEG_DENDRITIC_CEF - comparator):\n");
        for (size_t ci = 1; ci < arms_p1.size(); ++ci) {
            const auto& cname = arms_p1[ci];
            const auto& cres = all_res[cname];
            std::vector<double> dc, dr, ds, do_;
            for (int r = 0; r < n_roots; ++r) {
                dc.push_back(base_res[r].cum_rwd - cres[r].cum_rwd);
                dr.push_back(base_res[r].rev_acc - cres[r].rev_acc);
                ds.push_back(base_res[r].sil_tr - cres[r].sil_tr);
                do_.push_back(base_res[r].ctx_orthog - cres[r].ctx_orthog);
            }
            double dc_m, dc_s, dr_m, dr_s, ds_m, ds_s, do_m, do_s;
            mean_sd(dc, dc_m, dc_s); mean_sd(dr, dr_m, dr_s); mean_sd(ds, ds_m, ds_s); mean_sd(do_, do_m, do_s);
            std::printf("  vs %-24s | dCUM=%+7.2f (sd=%.2f) | dREV=%+6.3f | dSIL=%+6.3f | dORT=%+6.3f\n",
                        cname.c_str(), dc_m, dc_s, dr_m, ds_m, do_m);
            js << "        \"" << cname << "\": {\"d_cum_mean\":" << dc_m << ",\"d_cum_sd\":" << dc_s
               << ",\"d_rev_mean\":" << dr_m << ",\"d_rev_sd\":" << dr_s
               << ",\"d_sil_mean\":" << ds_m << ",\"d_sil_sd\":" << ds_s
               << ",\"d_ort_mean\":" << do_m << ",\"d_ort_sd\":" << do_s << "}"
               << (ci + 1 < arms_p1.size() ? "," : "") << "\n";
        }
        js << "      }\n    }" << (ti + 1 < topos.size() ? "," : "") << "\n";
    }
    js << "  },\n  \"part2_async_stream\": {\n    \"arms\": {\n";

    std::printf("\nSO-10 Epoch 12 Part 2 | ASYNC_INCOMMENSURATE_STREAM (T_cue=3, T_sec=5, val_delay=4..9) | Seeds=%llu..%llu\n",
                (unsigned long long)seed_start, (unsigned long long)(seed_start + n_roots - 1));
    std::printf("%-26s | %9s | %9s | %13s | %s\n", "ARM", "ASYNC_ACC", "ASYNC_REV", "ASYNC_CUM_RWD", "FIN");
    std::printf("%s\n", std::string(76, '-').c_str());

    std::map<std::string, std::vector<so10e12::Part2Metrics>> all_p2;
    for (size_t ai = 0; ai < arms_p2.size(); ++ai) {
        const auto& arm = arms_p2[ai];
        std::vector<so10e12::Part2Metrics> res;
        for (int r = 0; r < n_roots; ++r) res.push_back(so10e12::run_part2_async(arm, seed_start + r));
        all_p2[arm] = res;

        auto ext = [&](auto fn) {
            std::vector<double> v;
            for (const auto& x : res) v.push_back(fn(x));
            return v;
        };
        double acc_m, acc_s, rev_m, rev_s, cum_m, cum_s;
        mean_sd(ext([](const auto& x){ return x.async_acc; }), acc_m, acc_s);
        mean_sd(ext([](const auto& x){ return x.async_rev; }), rev_m, rev_s);
        mean_sd(ext([](const auto& x){ return x.async_cum_rwd; }), cum_m, cum_s);
        bool fin = true;
        for (const auto& x : res) if (!x.is_finite) fin = false;

        std::printf("%-26s | %9.3f | %9.3f | %+13.2f | %s\n",
                    arm.c_str(), acc_m, rev_m, cum_m, fin ? "OK" : "NaN");

        js << "      \"" << arm << "\": {\n";
        js << "        \"async_acc_mean\": " << acc_m << ", \"async_acc_sd\": " << acc_s << ",\n";
        js << "        \"async_rev_mean\": " << rev_m << ", \"async_rev_sd\": " << rev_s << ",\n";
        js << "        \"async_cum_rwd_mean\": " << cum_m << ", \"async_cum_rwd_sd\": " << cum_s << ",\n";
        js << "        \"is_finite_all\": " << (fin ? "true" : "false") << ",\n";
        js << "        \"per_seed\": [";
        for (size_t r = 0; r < res.size(); ++r) {
            js << "{\"seed\":" << res[r].seed << ",\"async_acc\":" << res[r].async_acc
               << ",\"async_rev\":" << res[r].async_rev << ",\"async_cum_rwd\":" << res[r].async_cum_rwd
               << ",\"fin\":" << (res[r].is_finite ? "true" : "false") << "}"
               << (r + 1 < res.size() ? "," : "");
        }
        js << "]\n      }" << (ai + 1 < arms_p2.size() ? "," : "") << "\n";
    }

    js << "    },\n    \"paired_vs_multiseg\": {\n";
    const auto& p2_base = all_p2["MULTISEG_DENDRITIC_CEF"];
    std::printf("Paired diffs Part 2 (MULTISEG_DENDRITIC_CEF - comparator):\n");
    for (size_t ci = 1; ci < arms_p2.size(); ++ci) {
        const auto& cname = arms_p2[ci];
        const auto& cres = all_p2[cname];
        std::vector<double> da, dr, dc;
        for (int r = 0; r < n_roots; ++r) {
            da.push_back(p2_base[r].async_acc - cres[r].async_acc);
            dr.push_back(p2_base[r].async_rev - cres[r].async_rev);
            dc.push_back(p2_base[r].async_cum_rwd - cres[r].async_cum_rwd);
        }
        double da_m, da_s, dr_m, dr_s, dc_m, dc_s;
        mean_sd(da, da_m, da_s); mean_sd(dr, dr_m, dr_s); mean_sd(dc, dc_m, dc_s);
        std::printf("  vs %-24s | dACC=%+6.3f (sd=%.3f) | dREV=%+6.3f | dCUM=%+7.2f\n",
                    cname.c_str(), da_m, da_s, dr_m, dc_m);
        js << "      \"" << cname << "\": {\"d_acc_mean\":" << da_m << ",\"d_acc_sd\":" << da_s
           << ",\"d_rev_mean\":" << dr_m << ",\"d_rev_sd\":" << dr_s
           << ",\"d_cum_mean\":" << dc_m << ",\"d_cum_sd\":" << dc_s << "}"
           << (ci + 1 < arms_p2.size() ? "," : "") << "\n";
    }
    js << "    }\n  }\n}\n";

    if (!out_path.empty()) {
        std::filesystem::create_directories(std::filesystem::path(out_path).parent_path());
        std::ofstream ofs(out_path);
        ofs << js.str();
        std::printf("\nSaved JSON to %s\n", out_path.c_str());
    }
    return 0;
}
