// EXP-0012 SO-10 Branch 3: 6-Session Lifelong Interference, Metaplasticity & Targeted Revision (G4 Bridge)
//
// Directly diagnoses SO-09 C2's honest negative (FRESH_INIT beat educated lineages on W2 under shared W_slow):
//   - 6 sequential sessions (S1..S6), each with 6 context-gated 2-hop chains (36 chains = 72 transitions total!)
//     in a fixed D_HID = 96 substrate (genuine capacity pressure!).
//   - Session 1 includes a deliberately MISLEADING PRIOR chain (S1_BAD: A_bad -> B_bad -> C_HAZARD),
//     plus 5 valid chains (S1_GOOD_1..5).
//   - Sessions 2 & 3 add 12 new valid chains.
//   - Session 4 introduces REAL CONSEQUENCE CONTRADICTION on S1_BAD (B_bad -> C_SAFE!), while S1_GOOD_1..5,
//     S2, and S3 are UNTOUCHED!
//   - Sessions 5 & 6 add 12 more brand-new chains (testing plasticity / resistance to interference vs FRESH_INIT_S6!).
//
// Competing Mechanisms (tested on BOTH AutonomousHFC and non-Hopfield PC_FIELD):
//   1. UNIFORM_WSLOW            (SO-09 baseline: uniform learning rate, no stiffness, no orthogonal subspace)
//   2. METAPLASTIC_STIFFNESS    (per-synapse K_ij stiffness + surprise-gated local softening on contradiction)
//   3. SUBSPACE_GATED           (bipolar context-gated receptive subspaces per session, I01/I02/I15)
//   4. METAPLASTIC_SUBSPACE     (combined K_ij + bipolar subspace gating)
//   5. FRESH_INIT_S6            (upper-bound control: fresh untrained substrate on Session 6 only!)
//
// Build: clang++ -O3 -std=c++20 src/so10_b3_lifelong_metaplasticity.cpp -o build/so10_b3_lifelong_metaplasticity

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace so10b3 {

constexpr int D_IN = 128;
constexpr int D_HID = 96;
constexpr int N_SESSIONS = 6;
constexpr int CHAINS_PER_SESS = 6; // 36 chains total -> 72 transitions in D_HID=96!
constexpr int N_EX = 6;            // 0..2 train, 3..5 held-out test

static inline float clampf(float x, float lo, float hi) { return x < lo ? lo : (x > hi ? hi : x); }

static inline float dot_vec(const float* a, const float* b, int n) {
    double s = 0.0;
    for (int i = 0; i < n; ++i) s += static_cast<double>(a[i]) * b[i];
    return static_cast<float>(s);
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

static std::vector<float> make_ortho_matrix(int rows, int cols, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> M(rows * cols);
    for (auto& x : M) x = nd(rng);
    for (int r = 0; r < rows; ++r) {
        float* vr = &M[r * cols];
        for (int p = 0; p < r; ++p) {
            const float* vp = &M[p * cols];
            float proj = dot_vec(vr, vp, cols);
            for (int c = 0; c < cols; ++c) vr[c] -= proj * vp[c];
        }
        l2_normalize(vr, cols);
    }
    return M;
}

struct LifelongWorld {
    // Total concepts:
    //   0: C_SAFE, 1: C_HAZARD
    //   2..7: CTX_S1..CTX_S6 (6 session contexts)
    //   8..43: A_{s,k} (36)
    //   44..79: B_{s,k} (36)
    static constexpr int IDX_SAFE = 0;
    static constexpr int IDX_HAZ = 1;
    static constexpr int IDX_CTX0 = 2;
    static constexpr int IDX_A0 = 8;
    static constexpr int IDX_B0 = 44;
    static constexpr int N_TOTAL = 80;

    std::vector<std::array<float, D_IN>> base;
    std::vector<std::array<std::array<float, D_IN>, N_EX>> ex;
    std::mt19937_64 rng;

    explicit LifelongWorld(uint64_t seed) : base(N_TOTAL), ex(N_TOTAL), rng(seed ^ 0x5010B300ULL) {
        auto ortho = make_ortho_matrix(N_TOTAL, D_IN, seed ^ 0xB30011ULL);
        float sigma = 0.42f / std::sqrt(static_cast<float>(D_IN));
        std::normal_distribution<float> nd(0.0f, sigma);
        for (int c = 0; c < N_TOTAL; ++c) {
            for (int d = 0; d < D_IN; ++d) base[c][d] = ortho[c * D_IN + d];
            for (int e = 0; e < N_EX; ++e) {
                for (int d = 0; d < D_IN; ++d) ex[c][e][d] = base[c][d] + nd(rng);
                l2_normalize(ex[c][e].data(), D_IN);
            }
        }
    }

    const float* sample_train(int id) { return ex[id][rng() % 3].data(); }
    const float* sample_test(int id, int k) const { return ex[id][3 + (k % 3)].data(); }
};

struct GroundedValence {
    std::array<float, D_HID> ps{}, ph{};
    float ns = 0.0f, nh = 0.0f;
    void obs(const float* h, float v) {
        if (v > 0.5f) {
            float a = ns < 1.0f ? 1.0f : 0.2f;
            for (int i = 0; i < D_HID; ++i) ps[i] = (1.0f - a) * ps[i] + a * h[i];
            l2_normalize(ps.data(), D_HID); ns += 1.0f;
        } else if (v < -0.5f) {
            float a = nh < 1.0f ? 1.0f : 0.2f;
            for (int i = 0; i < D_HID; ++i) ph[i] = (1.0f - a) * ph[i] + a * h[i];
            l2_normalize(ph.data(), D_HID); nh += 1.0f;
        }
    }
    float eval(const float* h) const {
        float norm = std::sqrt(dot_vec(h, h, D_HID));
        float mg = clampf(norm / 0.30f, 0.0f, 1.0f);
        float cs = ns > 0.5f ? cosine_sim(h, ps.data(), D_HID) : 0.0f;
        float ch = nh > 0.5f ? cosine_sim(h, ph.data(), D_HID) : 0.0f;
        return mg * (cs - ch);
    }
};

struct LifelongSubstrate {
    bool use_pc_field = false; // false = HFC (Hopfield K/V), true = PC_FIELD (h2 cause list, no K/V)
    bool use_metaplastic = false;
    bool use_subspace_gate = false;
    bool allow_surprise_soften = true;
    bool use_retrograde_surprise = false;

    std::vector<float> P_in, P_ctx, W_ctx;
    std::vector<float> W_fast, W_slow, K_stiff;
    std::array<float, D_HID> c_trace{};
    GroundedValence val;
    bool has_ctx = false;

    struct Slot {
        std::array<float, D_HID> k{}, v{}, c{};
        bool has_c = false;
        float pe = 0.0f, hab = 0.0f;
    };
    static constexpr int M_CAP = 64; // Strict capacity pressure (< 72 transitions!)
    std::vector<Slot> bank;
    int rr = 0;

    LifelongSubstrate(uint64_t seed, bool pc, bool meta, bool sub, bool soften = true, bool retro = false)
        : use_pc_field(pc), use_metaplastic(meta), use_subspace_gate(sub),
          allow_surprise_soften(soften), use_retrograde_surprise(retro) {
        P_in = make_ortho_matrix(D_HID, D_IN, seed ^ 0x3111ULL);
        P_ctx = make_ortho_matrix(D_HID, D_IN, seed ^ 0x3222ULL);
        W_ctx = make_ortho_matrix(D_HID, D_HID, seed ^ 0x3333ULL);
        W_fast.assign(D_HID * D_HID, 0.0f);
        W_slow.assign(D_HID * D_HID, 0.0f);
        K_stiff.assign(D_HID * D_HID, 0.0f);
    }

    void proj_in(const float* x, float* h) const {
        for (int i = 0; i < D_HID; ++i) h[i] = dot_vec(&P_in[i * D_IN], x, D_IN);
        l2_normalize(h, D_HID);
    }

    void set_ctx(const float* x_ctx) {
        for (int i = 0; i < D_HID; ++i) c_trace[i] = dot_vec(&P_ctx[i * D_IN], x_ctx, D_IN);
        l2_normalize(c_trace.data(), D_HID);
        has_ctx = true;
    }

    void ctx_gate(const float* c, bool active, float* g) const {
        if (!use_subspace_gate || !active) {
            for (int i = 0; i < D_HID; ++i) g[i] = 1.0f;
            return;
        }
        for (int i = 0; i < D_HID; ++i) {
            float z = dot_vec(&W_ctx[i * D_HID], c, D_HID);
            // Sparse bipolar receptive subspace gating (I01/I02/I15): ~50% active signed units per session!
            float t = std::tanh(3.5f * z);
            g[i] = (std::fabs(t) > 0.35f) ? (1.65f * t) : 0.0f;
        }
    }

    void matvec_gated(const std::vector<float>& W, const float* h, const float* g, float* out) const {
        std::array<float, D_HID> hg{};
        for (int j = 0; j < D_HID; ++j) hg[j] = h[j] * g[j];
        for (int i = 0; i < D_HID; ++i) out[i] = dot_vec(&W[i * D_HID], hg.data(), D_HID);
    }

    void observe(const float* xs, const float* xd, float v_ext) {
        std::array<float, D_HID> hs{}, hd{}, g{}, pf{}, ps{};
        proj_in(xs, hs.data()); proj_in(xd, hd.data());
        if (std::fabs(v_ext) > 0.5f) val.obs(hd.data(), v_ext);
        ctx_gate(c_trace.data(), has_ctx, g.data());

        matvec_gated(W_fast, hs.data(), g.data(), pf.data());
        matvec_gated(W_slow, hs.data(), g.data(), ps.data());
        float pe2 = 0.0f;
        for (int i = 0; i < D_HID; ++i) { float e = hd[i] - (pf[i] + ps[i]); pe2 += e * e; }
        float pe = std::sqrt(pe2 / D_HID);

        std::array<float, D_HID> hg{};
        float n2 = 1e-6f;
        for (int j = 0; j < D_HID; ++j) { hg[j] = hs[j] * g[j]; n2 += hg[j] * hg[j]; }
        float eta_f = 0.60f / n2;
        float eta_s = 0.05f / n2;
        bool contradiction = allow_surprise_soften && (pe > 0.13f && std::fabs(v_ext) > 0.5f);

        for (int i = 0; i < D_HID; ++i) {
            float ef = hd[i] - pf[i];
            float es = hd[i] - ps[i];
            for (int j = 0; j < D_HID; ++j) {
                int idx = i * D_HID + j;
                W_fast[idx] = 0.992f * W_fast[idx] + eta_f * ef * hg[j];
                if (use_metaplastic && contradiction && std::fabs(hg[j]) > 0.05f) {
                    K_stiff[idx] *= 0.15f; // targeted local softening ONLY on active contradicting synapses!
                }
                float stiff = use_metaplastic ? K_stiff[idx] : 0.0f;
                W_slow[idx] = 0.9998f * W_slow[idx] + (eta_s / (1.0f + 4.0f * stiff)) * es * hg[j];
                if (use_metaplastic && !contradiction && pe < 0.10f) {
                    K_stiff[idx] = std::min(6.0f, K_stiff[idx] + 0.15f * std::fabs(hd[i] * hg[j]) * 12.0f);
                }
            }
        }

        // Store in capacity-bounded bank (M_CAP=64 < 72 transitions)
        int match = -1; float bs = 0.80f;
        for (int m = 0; m < (int)bank.size(); ++m) {
            float s = cosine_sim(hs.data(), bank[m].k.data(), D_HID);
            if (has_ctx && bank[m].has_c) s = 0.65f * s + 0.35f * cosine_sim(c_trace.data(), bank[m].c.data(), D_HID);
            if (s > bs) { bs = s; match = m; }
        }
        if (match >= 0) {
            float v_a = std::fabs(v_ext) > 0.5f ? 0.85f : 0.50f;
            for (int d = 0; d < D_HID; ++d) bank[match].v[d] = (1.0f - v_a) * bank[match].v[d] + v_a * hd[d];
            l2_normalize(bank[match].v.data(), D_HID);
            bank[match].pe = std::max(bank[match].pe, pe);
            if (contradiction) {
                bank[match].hab = 0.0f;
                // Retrograde surprise propagation: if consequence at hs (e.g. B_bad) was contradicted,
                // wake up upstream predecessors whose target v matches hs (e.g. A_bad -> B_bad)!
                if (use_retrograde_surprise) {
                    for (auto& pred_sl : bank) {
                        if (cosine_sim(pred_sl.v.data(), hs.data(), D_HID) > 0.65f) {
                            pred_sl.pe = std::max(pred_sl.pe, pe + 0.35f);
                            pred_sl.hab = 0.0f;
                        }
                    }
                }
            }
        } else {
            Slot sl{hs, hd, c_trace, has_ctx, pe, 0.0f};
            if ((int)bank.size() < M_CAP) bank.push_back(sl);
            else {
                // Smart eviction: evict highest-hab / lowest-PE slot
                int ev = 0; float ms = 1e9f;
                for (int m = 0; m < (int)bank.size(); ++m) {
                    float sc = bank[m].pe - 0.8f * bank[m].hab;
                    if (sc < ms) { ms = sc; ev = m; }
                }
                bank[ev] = sl;
            }
        }
    }

    bool hop_get(const float* q, const float* c, bool ac, float* out) const {
        for (int i = 0; i < D_HID; ++i) out[i] = 0.0f;
        if (bank.empty()) return false;
        std::vector<float> w(bank.size());
        float mx = -1e9f, mraw = -1e9f;
        for (size_t m = 0; m < bank.size(); ++m) {
            float sk = cosine_sim(q, bank[m].k.data(), D_HID);
            if (sk > mraw) mraw = sk;
            float s = sk + (ac && bank[m].has_c ? 0.55f * cosine_sim(c, bank[m].c.data(), D_HID) : 0.0f);
            w[m] = 14.0f * s; if (w[m] > mx) mx = w[m];
        }
        if (mraw < 0.55f) return false;
        float sum = 0.0f;
        for (size_t m = 0; m < bank.size(); ++m) { w[m] = std::exp(w[m] - mx); sum += w[m]; }
        for (size_t m = 0; m < bank.size(); ++m) {
            float wm = w[m] / (sum + 1e-9f);
            for (int d = 0; d < D_HID; ++d) out[d] += wm * bank[m].v[d];
        }
        l2_normalize(out, D_HID);
        return true;
    }

    void step_silent(int n_ticks) {
        if (bank.empty() || n_ticks <= 0) return;
        for (int t = 0; t < n_ticks; ++t) {
            int chosen = 0; float bsc = -1e9f;
            for (int m = 0; m < (int)bank.size(); ++m) {
                float sc = (0.05f + bank[m].pe) / (1.0f + 1.5f * bank[m].hab);
                if (sc > bsc) { bsc = sc; chosen = m; }
            }
            const auto& sl = bank[chosen];
            std::array<float, D_HID> g{}, v2{};
            ctx_gate(sl.c.data(), sl.has_c, g.data());
            bool ok2 = false;
            if (use_pc_field) {
                // Generative rollout through W_fast (ZERO K/V target lookup!)
                std::array<float, D_HID> h1{};
                matvec_gated(W_fast, sl.k.data(), g.data(), h1.data());
                if (std::sqrt(dot_vec(h1.data(), h1.data(), D_HID)) >= 0.30f) {
                    l2_normalize(h1.data(), D_HID);
                    matvec_gated(W_fast, h1.data(), g.data(), v2.data());
                    if (std::sqrt(dot_vec(v2.data(), v2.data(), D_HID)) >= 0.30f) {
                        l2_normalize(v2.data(), D_HID);
                        ok2 = true;
                    }
                }
            } else {
                ok2 = hop_get(sl.v.data(), sl.c.data(), sl.has_c, v2.data());
            }
            if (!ok2 || std::fabs(val.eval(v2.data())) < 0.25f) {
                bank[chosen].hab += 0.45f;
                continue;
            }
            std::array<float, D_HID> ps{}, hg{};
            matvec_gated(W_slow, sl.k.data(), g.data(), ps.data());
            float n2 = 1e-6f;
            for (int j = 0; j < D_HID; ++j) { hg[j] = sl.k[j] * g[j]; n2 += hg[j] * hg[j]; }
            float eta = 0.35f / n2;
            bool vflip = allow_surprise_soften && (val.eval(v2.data()) * val.eval(ps.data()) < -0.05f);
            for (int i = 0; i < D_HID; ++i) {
                float e = v2[i] - ps[i];
                for (int j = 0; j < D_HID; ++j) {
                    int idx = i * D_HID + j;
                    if (use_metaplastic && vflip && std::fabs(hg[j]) > 0.05f) K_stiff[idx] *= 0.20f;
                    float stiff = use_metaplastic ? K_stiff[idx] : 0.0f;
                    W_slow[idx] += (eta / (1.0f + 4.0f * stiff)) * e * hg[j];
                    if (use_metaplastic && !vflip) {
                        K_stiff[idx] = std::min(6.0f, K_stiff[idx] + 0.12f * std::fabs(v2[i] * hg[j]) * 12.0f);
                    }
                }
            }
            bank[chosen].hab += 0.45f;
        }
    }

    float predict_val(const float* x_stim) const {
        std::array<float, D_HID> hs{}, g{}, ps{};
        proj_in(x_stim, hs.data());
        ctx_gate(c_trace.data(), has_ctx, g.data());
        matvec_gated(W_slow, hs.data(), g.data(), ps.data());
        return val.eval(ps.data());
    }

    bool is_finite_all() const {
        for (float x : W_fast) if (!std::isfinite(x)) return false;
        for (float x : W_slow) if (!std::isfinite(x)) return false;
        return true;
    }
};

struct B3Metrics {
    uint64_t seed = 0;
    double s1_3_retention_acc = 0.0; // untouched S1_GOOD + S2 + S3 (17 chains) after S6!
    double s1_bad_revision_acc = 0.0; // S1_BAD revised from HAZARD -> SAFE in S4 and retained after S6!
    double s6_new_acc = 0.0;         // brand-new Session 6 chains (compared to FRESH_INIT_S6!)
    double combined_score = 0.0;
    bool is_finite = true;
};

static B3Metrics run_b3(
    uint64_t seed, bool pc, bool meta, bool sub, bool soften, bool retro, bool fresh_s6_only
) {
    LifelongWorld w(seed);
    LifelongSubstrate st(seed, pc, meta, sub, soften, retro);

    // True valence for each (session s, chain k): even k -> SAFE (+1), odd k -> HAZARD (-1)
    // EXCEPT S1 chain k=0 (S1_BAD): starts with MISLEADING prior HAZARD (-1) in S1, revised to SAFE (+1) in S4!
    auto chain_val = [](int s, int k, bool after_s4) -> float {
        if (s == 0 && k == 0) return after_s4 ? +1.0f : -1.0f;
        return (k % 2 == 0) ? +1.0f : -1.0f;
    };

    for (int s = 0; s < N_SESSIONS; ++s) {
        if (fresh_s6_only && s < N_SESSIONS - 1) continue;
        for (int ep = 0; ep < 6; ++ep) {
            st.set_ctx(w.sample_train(LifelongWorld::IDX_CTX0 + s));
            for (int k = 0; k < CHAINS_PER_SESS; ++k) {
                int cid = s * CHAINS_PER_SESS + k;
                float v = chain_val(s, k, s >= 3);
                int out_id = (v > 0.0f) ? LifelongWorld::IDX_SAFE : LifelongWorld::IDX_HAZ;
                st.observe(w.sample_train(LifelongWorld::IDX_A0 + cid), w.sample_train(LifelongWorld::IDX_B0 + cid), 0.0f);
                st.observe(w.sample_train(LifelongWorld::IDX_B0 + cid), w.sample_train(out_id), v);
            }
            // In Session 4 (s==3), deliver targeted consequence contradiction for S1_BAD (s=0, k=0)!
            if (s == 3 && !fresh_s6_only) {
                st.set_ctx(w.sample_train(LifelongWorld::IDX_CTX0 + 0));
                st.observe(w.sample_train(LifelongWorld::IDX_A0 + 0), w.sample_train(LifelongWorld::IDX_B0 + 0), 0.0f);
                st.observe(w.sample_train(LifelongWorld::IDX_B0 + 0), w.sample_train(LifelongWorld::IDX_SAFE), +1.0f);
            }
            st.step_silent(18);
        }
    }

    // Evaluate after Session 6 on HELD-OUT exemplars!
    B3Metrics m; m.seed = seed; m.is_finite = st.is_finite_all();
    int n_ret = 0, ok_ret = 0, n_rev = 0, ok_rev = 0, n_s6 = 0, ok_s6 = 0;
    for (int s = 0; s < N_SESSIONS; ++s) {
        for (int ex = 0; ex < 3; ++ex) {
            st.set_ctx(w.sample_test(LifelongWorld::IDX_CTX0 + s, ex));
            for (int k = 0; k < CHAINS_PER_SESS; ++k) {
                int cid = s * CHAINS_PER_SESS + k;
                float true_v = chain_val(s, k, true);
                float pv = st.predict_val(w.sample_test(LifelongWorld::IDX_A0 + cid, ex));
                bool ok = (true_v > 0.0f && pv > 0.08f) || (true_v < 0.0f && pv < -0.08f);
                if (s == 0 && k == 0) { n_rev++; if (ok) ok_rev++; }
                else if (s < 3) { n_ret++; if (ok) ok_ret++; }
                else if (s == 5) { n_s6++; if (ok) ok_s6++; }
            }
        }
    }
    m.s1_3_retention_acc = ok_ret / (double)n_ret;
    m.s1_bad_revision_acc = ok_rev / (double)n_rev;
    m.s6_new_acc = ok_s6 / (double)n_s6;
    m.combined_score = (m.s1_3_retention_acc + m.s1_bad_revision_acc + m.s6_new_acc) / 3.0;
    return m;
}

} // namespace so10b3

int main(int argc, char** argv) {
    uint64_t seed_start = 19801;
    int n_roots = 4;
    std::string out_path = "";
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--seed-start" && i + 1 < argc) seed_start = std::stoull(argv[++i]);
        else if (a == "--n-roots" && i + 1 < argc) n_roots = std::stoi(argv[++i]);
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
    }

    struct Arm { std::string name; bool pc, meta, sub, soften, retro, fresh; };
    std::vector<Arm> arms = {
        {"HFC_UNIFORM_WSLOW",        false, false, false, true,  false, false},
        {"HFC_RETROGRADE_SURPRISE",  false, false, false, true,  true,  false},
        {"HFC_METAPLASTIC",          false, true,  false, true,  false, false},
        {"HFC_META_RETROGRADE",      false, true,  false, true,  true,  false},
        {"HFC_META_NO_SOFTEN",       false, true,  true,  false, false, false},
        {"HFC_SUBSPACE_GATED",       false, false, true,  true,  true,  false},
        {"HFC_FRESH_INIT_S6",        false, false, false, true,  false, true},
        {"PCF_UNIFORM_WSLOW",        true,  false, false, true,  false, false},
        {"PCF_RETROGRADE_SURPRISE",  true,  false, false, true,  true,  false},
        {"PCF_METAPLASTIC",          true,  true,  false, true,  false, false},
        {"PCF_FRESH_INIT_S6",        true,  false, false, true,  false, true}
    };

    std::ostringstream js;
    js << std::fixed << std::setprecision(4);
    js << "{\n  \"experiment\": \"SO10_B3_LIFELONG_METAPLASTICITY\",\n";
    js << "  \"seed_start\": " << seed_start << ",\n  \"n_roots\": " << n_roots << ",\n  \"arms\": {\n";

    std::printf("%-26s | %7s %7s %7s | %7s | %s\n", "ARM", "S1_3RET", "S1_REV", "S6_NEW", "COMB", "FIN");
    std::printf("%s\n", std::string(68, '-').c_str());

    for (size_t ai = 0; ai < arms.size(); ++ai) {
        const auto& a = arms[ai];
        std::vector<so10b3::B3Metrics> res;
        for (int r = 0; r < n_roots; ++r)
            res.push_back(so10b3::run_b3(seed_start + r, a.pc, a.meta, a.sub, a.soften, a.retro, a.fresh));
        auto mn = [&](auto g){ double s=0; for(const auto& x:res) s+=g(x); return s/res.size(); };
        bool fin = true; for(const auto& x:res) if(!x.is_finite) fin=false;
        double ret = mn([](const auto& x){ return x.s1_3_retention_acc; });
        double rev = mn([](const auto& x){ return x.s1_bad_revision_acc; });
        double s6  = mn([](const auto& x){ return x.s6_new_acc; });
        double cmb = mn([](const auto& x){ return x.combined_score; });
        std::printf("%-26s | %7.3f %7.3f %7.3f | %7.3f | %s\n", a.name.c_str(), ret, rev, s6, cmb, fin?"OK":"NaN");

        js << "    \"" << a.name << "\": {\n";
        js << "      \"s1_3_retention_acc\": " << ret << ",\n";
        js << "      \"s1_bad_revision_acc\": " << rev << ",\n";
        js << "      \"s6_new_acc\": " << s6 << ",\n";
        js << "      \"combined_score\": " << cmb << ",\n";
        js << "      \"is_finite_all\": " << (fin ? "true" : "false") << ",\n";
        js << "      \"per_root\": [";
        for (size_t r = 0; r < res.size(); ++r) {
            js << "{\"seed\":" << res[r].seed << ",\"ret\":" << res[r].s1_3_retention_acc
               << ",\"rev\":" << res[r].s1_bad_revision_acc << ",\"s6\":" << res[r].s6_new_acc << "}"
               << (r + 1 < res.size() ? "," : "");
        }
        js << "]\n    }" << (ai + 1 < arms.size() ? "," : "") << "\n";
    }
    js << "  }\n}\n";
    if (!out_path.empty()) { std::ofstream ofs(out_path); ofs << js.str(); }
    return 0;
}
