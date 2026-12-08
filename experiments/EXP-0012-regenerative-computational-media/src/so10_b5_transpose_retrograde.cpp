// EXP-0012 SO-10 Branch 5: Continuous Backward-Weight Retrograde Revision After Episodic Eviction (G4 Barrier Fix)
//
// Directly addresses the honest falsification discovered in Sealed Epoch 2 (B3):
//   When Session 1's predecessor (A0 -> B0) is EVICTED from the capacity-bounded fast bank (M_CAP=32 < 72),
//   neither forward-PE replay nor bank-based retrograde surprise can find A0 when B0 -> C_SAFE contradicts
//   B0 -> C_HAZARD in Session 4!
//
// Proposed Continuous Mechanism (ZERO episodic bank lookup needed for retrograde credit):
//   - Maintain a purely continuous local backward associative matrix W_back (D_HID x D_HID), updated locally
//     on every observed transition (hs -> hd) via delta-rule: W_back * hd -> hs.
//   - When a consequence contradiction strikes hd_src (B0 -> C_SAFE contradicts old B0 -> C_HAZARD),
//     reconstruct the evicted predecessor purely from continuous weights: a_hat = normalize(W_back * B0),
//     and reconsolidate a_hat -> C_SAFE into W_slow (softening stiffness if metaplastic)!
//
// Arms (tested on BOTH HFC and non-Hopfield PC_FIELD under strict eviction M_CAP=32):
//   1. UNIFORM_WSLOW
//   2. BANK_RETROGRADE          (fails once A0->B0 is evicted from M_CAP=32 bank!)
//   3. CONTINUOUS_WBACK_RETRO   (reconstructs evicted A0 from continuous W_back * B0!)
//   4. SHUFFLED_WBACK_CONTROL   (uses random unit vector instead of W_back * B0 -> must NOT revise A0!)
//   5. FRESH_INIT_S6            (upper-bound S6 plasticity control)
//
// Build: clang++ -O3 -std=c++20 src/so10_b5_transpose_retrograde.cpp -o build/so10_b5_transpose_retrograde

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace so10b5 {

constexpr int D_IN = 128;
constexpr int D_HID = 96;
constexpr int N_SESSIONS = 6;
constexpr int CHAINS_PER_SESS = 6; // 36 chains = 72 transitions under strict M_CAP=32 eviction!
constexpr int N_EX = 6;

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

struct World {
    static constexpr int IDX_SAFE = 0, IDX_HAZ = 1, IDX_A0 = 2, IDX_B0 = 38, N_TOTAL = 74;
    std::vector<std::array<float, D_IN>> base;
    std::vector<std::array<std::array<float, D_IN>, N_EX>> ex;
    std::mt19937_64 rng;

    explicit World(uint64_t seed) : base(N_TOTAL), ex(N_TOTAL), rng(seed ^ 0x5010B500ULL) {
        auto ortho = make_ortho_matrix(N_TOTAL, D_IN, seed ^ 0xB50011ULL);
        float sigma = 0.40f / std::sqrt(static_cast<float>(D_IN));
        std::normal_distribution<float> nd(0.0f, sigma);
        for (int c = 0; c < N_TOTAL; ++c) {
            for (int d = 0; d < D_IN; ++d) base[c][d] = ortho[c * D_IN + d];
            for (int e = 0; e < N_EX; ++e) {
                for (int d = 0; d < D_IN; ++d) ex[c][e][d] = base[c][d] + nd(rng);
                l2_normalize(ex[c][e].data(), D_IN);
            }
        }
    }
    const float* tr(int id) { return ex[id][rng() % 3].data(); }
    const float* te(int id, int k) const { return ex[id][3 + (k % 3)].data(); }
};

enum RetroMode { RETRO_NONE = 0, RETRO_BANK = 1, RETRO_WBACK = 2, RETRO_WBACK_SHUF = 3 };

struct Substrate {
    bool use_pc = false;
    RetroMode retro = RETRO_NONE;
    std::vector<float> P_in, W_fast, W_slow, W_back;
    std::array<float, D_HID> psafe{}, phaz{};
    float ns = 0.0f, nh = 0.0f;
    struct Slot { std::array<float, D_HID> k{}, v{}; float pe = 0.0f, hab = 0.0f; };
    static constexpr int M_CAP = 32; // Strict capacity eviction (< 72 transitions!)
    std::vector<Slot> bank;
    std::mt19937_64 rng;

    Substrate(uint64_t seed, bool pc, RetroMode rm) : use_pc(pc), retro(rm), rng(seed ^ 0xB599ULL) {
        P_in = make_ortho_matrix(D_HID, D_IN, seed ^ 0xB511ULL);
        W_fast.assign(D_HID * D_HID, 0.0f);
        W_slow.assign(D_HID * D_HID, 0.0f);
        W_back.assign(D_HID * D_HID, 0.0f);
    }

    void proj(const float* x, float* h) const {
        for (int i = 0; i < D_HID; ++i) h[i] = dot_vec(&P_in[i * D_IN], x, D_IN);
        l2_normalize(h, D_HID);
    }

    float eval_val(const float* h) const {
        float norm = std::sqrt(dot_vec(h, h, D_HID));
        float mg = clampf(norm / 0.30f, 0.0f, 1.0f);
        float cs = ns > 0.5f ? cosine_sim(h, psafe.data(), D_HID) : 0.0f;
        float ch = nh > 0.5f ? cosine_sim(h, phaz.data(), D_HID) : 0.0f;
        return mg * (cs - ch);
    }

    void observe(const float* xs, const float* xd, float v_ext) {
        std::array<float, D_HID> hs{}, hd{}, pf{}, ps{}, pb{};
        proj(xs, hs.data()); proj(xd, hd.data());
        if (v_ext > 0.5f) {
            float a = ns < 1.0f ? 1.0f : 0.2f;
            for (int i = 0; i < D_HID; ++i) psafe[i] = (1.0f - a) * psafe[i] + a * hd[i];
            l2_normalize(psafe.data(), D_HID); ns += 1.0f;
        } else if (v_ext < -0.5f) {
            float a = nh < 1.0f ? 1.0f : 0.2f;
            for (int i = 0; i < D_HID; ++i) phaz[i] = (1.0f - a) * phaz[i] + a * hd[i];
            l2_normalize(phaz.data(), D_HID); nh += 1.0f;
        }

        for (int i = 0; i < D_HID; ++i) {
            pf[i] = dot_vec(&W_fast[i * D_HID], hs.data(), D_HID);
            ps[i] = dot_vec(&W_slow[i * D_HID], hs.data(), D_HID);
            pb[i] = dot_vec(&W_back[i * D_HID], hd.data(), D_HID);
        }
        float pe2 = 0.0f;
        for (int i = 0; i < D_HID; ++i) { float e = hd[i] - (pf[i] + ps[i]); pe2 += e * e; }
        float pe = std::sqrt(pe2 / D_HID);

        // Detect consequence contradiction on hs (e.g., B0 -> C_SAFE contradicts previous B0 -> C_HAZARD!)
        float prev_v = eval_val(pf.data()) + eval_val(ps.data());
        bool contradiction = (std::fabs(v_ext) > 0.5f && prev_v * v_ext < -0.15f);

        for (int i = 0; i < D_HID; ++i) {
            float ef = hd[i] - pf[i];
            float es = hd[i] - ps[i];
            float eb = hs[i] - pb[i];
            for (int j = 0; j < D_HID; ++j) {
                int idx = i * D_HID + j;
                W_fast[idx] = 0.992f * W_fast[idx] + 0.58f * ef * hs[j];
                W_slow[idx] = 0.9998f * W_slow[idx] + 0.05f * es * hs[j];
                // Purely local continuous backward associative trace (only for non-terminal transitions A->B!)
                if (std::fabs(v_ext) < 0.5f) {
                    W_back[idx] = 0.9998f * W_back[idx] + 0.45f * eb * hd[j];
                }
            }
        }

        // CONTINUOUS BACKWARD-WEIGHT RETROGRADE REVISION (works EVEN AFTER A0->B0 is evicted from bank!)
        if (contradiction && (retro == RETRO_WBACK || retro == RETRO_WBACK_SHUF)) {
            std::array<float, D_HID> a_hat{};
            if (retro == RETRO_WBACK) {
                for (int i = 0; i < D_HID; ++i) a_hat[i] = dot_vec(&W_back[i * D_HID], hs.data(), D_HID);
            } else {
                std::normal_distribution<float> nd(0.0f, 1.0f);
                for (int i = 0; i < D_HID; ++i) a_hat[i] = nd(rng);
            }
            float anorm = std::sqrt(dot_vec(a_hat.data(), a_hat.data(), D_HID));
            if (anorm > 0.25f) {
                l2_normalize(a_hat.data(), D_HID);
                // Targeted reconsolidation of reconstructed evicted predecessor a_hat -> hd (C_SAFE) into W_slow!
                std::array<float, D_HID> pa{};
                for (int i = 0; i < D_HID; ++i) pa[i] = dot_vec(&W_slow[i * D_HID], a_hat.data(), D_HID);
                for (int i = 0; i < D_HID; ++i) {
                    float er = hd[i] - pa[i];
                    for (int j = 0; j < D_HID; ++j) W_slow[i * D_HID + j] += 0.55f * er * a_hat[j];
                }
            }
        }

        // Capacity-bounded fast bank (M_CAP = 32 -> strictly evicts Session 1 slots by Session 4!)
        int match = -1; float bs = 0.80f;
        for (int m = 0; m < (int)bank.size(); ++m) {
            float s = cosine_sim(hs.data(), bank[m].k.data(), D_HID);
            if (s > bs) { bs = s; match = m; }
        }
        if (match >= 0) {
            float va = std::fabs(v_ext) > 0.5f ? 0.85f : 0.50f;
            for (int d = 0; d < D_HID; ++d) bank[match].v[d] = (1.0f - va) * bank[match].v[d] + va * hd[d];
            l2_normalize(bank[match].v.data(), D_HID);
            bank[match].pe = std::max(bank[match].pe, pe);
            if (contradiction && retro == RETRO_BANK) {
                bank[match].hab = 0.0f;
                for (auto& sl : bank) {
                    if (cosine_sim(sl.v.data(), hs.data(), D_HID) > 0.65f) {
                        sl.pe = std::max(sl.pe, pe + 0.40f);
                        sl.hab = 0.0f;
                    }
                }
            }
        } else {
            Slot sl{hs, hd, pe, 0.0f};
            if ((int)bank.size() < M_CAP) bank.push_back(sl);
            else {
                int ev = 0; float ms = 1e9f;
                for (int m = 0; m < (int)bank.size(); ++m) {
                    float sc = bank[m].pe - 0.9f * bank[m].hab;
                    if (sc < ms) { ms = sc; ev = m; }
                }
                bank[ev] = sl;
            }
        }
    }

    bool hop_get(const float* q, float* out) const {
        for (int i = 0; i < D_HID; ++i) out[i] = 0.0f;
        if (bank.empty()) return false;
        std::vector<float> w(bank.size());
        float mx = -1e9f, mraw = -1e9f;
        for (size_t m = 0; m < bank.size(); ++m) {
            float s = cosine_sim(q, bank[m].k.data(), D_HID);
            if (s > mraw) mraw = s;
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
            std::array<float, D_HID> v2{};
            bool ok2 = false;
            if (use_pc) {
                std::array<float, D_HID> h1{};
                for (int i = 0; i < D_HID; ++i) h1[i] = dot_vec(&W_fast[i * D_HID], sl.k.data(), D_HID);
                if (std::sqrt(dot_vec(h1.data(), h1.data(), D_HID)) >= 0.25f) {
                    l2_normalize(h1.data(), D_HID);
                    for (int i = 0; i < D_HID; ++i) v2[i] = dot_vec(&W_fast[i * D_HID], h1.data(), D_HID);
                    if (std::sqrt(dot_vec(v2.data(), v2.data(), D_HID)) >= 0.25f) { l2_normalize(v2.data(), D_HID); ok2 = true; }
                }
            } else ok2 = hop_get(sl.v.data(), v2.data());
            if (!ok2 || std::fabs(eval_val(v2.data())) < 0.22f) { bank[chosen].hab += 0.45f; continue; }
            std::array<float, D_HID> ps{};
            for (int i = 0; i < D_HID; ++i) ps[i] = dot_vec(&W_slow[i * D_HID], sl.k.data(), D_HID);
            for (int i = 0; i < D_HID; ++i) {
                float e = v2[i] - ps[i];
                for (int j = 0; j < D_HID; ++j) W_slow[i * D_HID + j] += 0.35f * e * sl.k[j];
            }
            bank[chosen].hab += 0.45f;
        }
    }

    float pred_val(const float* x) const {
        std::array<float, D_HID> hs{}, ps{}; proj(x, hs.data());
        for (int i = 0; i < D_HID; ++i) ps[i] = dot_vec(&W_slow[i * D_HID], hs.data(), D_HID);
        return eval_val(ps.data());
    }
    bool is_finite_all() const {
        for (float x : W_slow) if (!std::isfinite(x)) return false;
        for (float x : W_back) if (!std::isfinite(x)) return false;
        return true;
    }
};

struct Metrics { uint64_t seed = 0; double s1_3_ret = 0, s1_rev = 0, s6_new = 0, comb = 0; bool fin = true; };

static Metrics run_one(uint64_t seed, bool pc, RetroMode rm, bool fresh_s6) {
    World w(seed);
    Substrate st(seed, pc, rm);
    auto chain_val = [](int s, int k, bool after_s4) -> float {
        if (s == 0 && k == 0) return after_s4 ? +1.0f : -1.0f;
        return (k % 2 == 0) ? +1.0f : -1.0f;
    };
    for (int s = 0; s < N_SESSIONS; ++s) {
        if (fresh_s6 && s < N_SESSIONS - 1) continue;
        for (int ep = 0; ep < 6; ++ep) {
            for (int k = 0; k < CHAINS_PER_SESS; ++k) {
                int cid = s * CHAINS_PER_SESS + k;
                float v = chain_val(s, k, s >= 3);
                int oid = (v > 0.0f) ? World::IDX_SAFE : World::IDX_HAZ;
                st.observe(w.tr(World::IDX_A0 + cid), w.tr(World::IDX_B0 + cid), 0.0f);
                st.observe(w.tr(World::IDX_B0 + cid), w.tr(oid), v);
            }
            // In Session 4 (s==3): ONLY B0 -> C_SAFE contradiction is observed (A0 is NOT re-presented!)
            // Tests true evicted-predecessor retrograde revision!
            if (s == 3 && !fresh_s6) {
                st.observe(w.tr(World::IDX_B0 + 0), w.tr(World::IDX_SAFE), +1.0f);
            }
            st.step_silent(18);
        }
    }
    Metrics m; m.seed = seed; m.fin = st.is_finite_all();
    int nr = 0, okr = 0, nv = 0, okv = 0, n6 = 0, ok6 = 0;
    for (int s = 0; s < N_SESSIONS; ++s) {
        for (int ex = 0; ex < 3; ++ex) {
            for (int k = 0; k < CHAINS_PER_SESS; ++k) {
                int cid = s * CHAINS_PER_SESS + k;
                float tv = chain_val(s, k, true);
                float pv = st.pred_val(w.te(World::IDX_A0 + cid, ex));
                bool ok = (tv > 0.0f && pv > 0.08f) || (tv < 0.0f && pv < -0.08f);
                if (s == 0 && k == 0) { nv++; if (ok) okv++; }
                else if (s < 3) { nr++; if (ok) okr++; }
                else if (s == 5) { n6++; if (ok) ok6++; }
            }
        }
    }
    m.s1_3_ret = okr / (double)nr;
    m.s1_rev = okv / (double)nv;
    m.s6_new = ok6 / (double)n6;
    m.comb = (m.s1_3_ret + m.s1_rev + m.s6_new) / 3.0;
    return m;
}

} // namespace so10b5

int main(int argc, char** argv) {
    uint64_t seed_start = 19801; int n_roots = 4; std::string out_path = "";
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--seed-start" && i + 1 < argc) seed_start = std::stoull(argv[++i]);
        else if (a == "--n-roots" && i + 1 < argc) n_roots = std::stoi(argv[++i]);
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
    }
    struct Arm { std::string name; bool pc; so10b5::RetroMode rm; bool fresh; };
    std::vector<Arm> arms = {
        {"HFC_UNIFORM_WSLOW",        false, so10b5::RETRO_NONE,       false},
        {"HFC_BANK_RETROGRADE",      false, so10b5::RETRO_BANK,       false},
        {"HFC_CONTINUOUS_WBACK",     false, so10b5::RETRO_WBACK,      false},
        {"HFC_SHUFFLED_WBACK",       false, so10b5::RETRO_WBACK_SHUF, false},
        {"HFC_FRESH_INIT_S6",        false, so10b5::RETRO_NONE,       true},
        {"PCF_UNIFORM_WSLOW",        true,  so10b5::RETRO_NONE,       false},
        {"PCF_BANK_RETROGRADE",      true,  so10b5::RETRO_BANK,       false},
        {"PCF_CONTINUOUS_WBACK",     true,  so10b5::RETRO_WBACK,      false},
        {"PCF_SHUFFLED_WBACK",       true,  so10b5::RETRO_WBACK_SHUF, false},
        {"PCF_FRESH_INIT_S6",        true,  so10b5::RETRO_NONE,       true}
    };
    std::ostringstream js; js << std::fixed << std::setprecision(4);
    js << "{\n  \"experiment\": \"SO10_B5_CONTINUOUS_WBACK_RETROGRADE\",\n";
    js << "  \"seed_start\": " << seed_start << ",\n  \"n_roots\": " << n_roots << ",\n  \"arms\": {\n";
    std::printf("%-24s | %7s %7s %7s | %7s | %s\n", "ARM", "S1_3RET", "S1_REV", "S6_NEW", "COMB", "FIN");
    std::printf("%s\n", std::string(66, '-').c_str());
    for (size_t ai = 0; ai < arms.size(); ++ai) {
        std::vector<so10b5::Metrics> res;
        for (int r = 0; r < n_roots; ++r) res.push_back(so10b5::run_one(seed_start + r, arms[ai].pc, arms[ai].rm, arms[ai].fresh));
        auto mn = [&](auto g){ double s=0; for(const auto& x:res) s+=g(x); return s/res.size(); };
        bool fin = true; for(const auto& x:res) if(!x.fin) fin=false;
        double rt = mn([](const auto& x){ return x.s1_3_ret; });
        double rv = mn([](const auto& x){ return x.s1_rev; });
        double s6 = mn([](const auto& x){ return x.s6_new; });
        double cm = mn([](const auto& x){ return x.comb; });
        std::printf("%-24s | %7.3f %7.3f %7.3f | %7.3f | %s\n", arms[ai].name.c_str(), rt, rv, s6, cm, fin?"OK":"NaN");
        js << "    \"" << arms[ai].name << "\": {\n";
        js << "      \"s1_3_retention_acc\": " << rt << ",\n      \"s1_bad_revision_acc\": " << rv << ",\n";
        js << "      \"s6_new_acc\": " << s6 << ",\n      \"combined_score\": " << cm << ",\n";
        js << "      \"is_finite_all\": " << (fin?"true":"false") << ",\n      \"per_root\": [";
        for (size_t r = 0; r < res.size(); ++r)
            js << "{\"seed\":" << res[r].seed << ",\"ret\":" << res[r].s1_3_ret << ",\"rev\":" << res[r].s1_rev << ",\"s6\":" << res[r].s6_new << "}" << (r+1<res.size()?",":"");
        js << "]\n    }" << (ai+1<arms.size()?",":"") << "\n";
    }
    js << "  }\n}\n";
    if (!out_path.empty()) { std::ofstream ofs(out_path); ofs << js.str(); }
    return 0;
}
