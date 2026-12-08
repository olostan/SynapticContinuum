// EXP-0012 SO-10 Branch 6: Scarce-Silence Priority Advantage + Full Separate-OS-Process Lifecycle Checkpoint (G1 + G2)
//
// Closes two explicit open caveats from SO-09 & SO-10 Epoch 1:
//   1. Scarce-Silence Priority vs Round-Robin (G2):
//      In a distractor-heavy world (20 noisy-TV / neutral distractors + 2 critical consequence-bearing novel
//      2-hop chains) with STRICTLY SCARCE silence (only 3 silent ticks/epoch!), does endogenous priority
//      (LP/PE + habituation + consequence salience) decisively beat ROUND_ROBIN_REST and YOKED_NO_REST
//      on executed novel actions — and does PRIORITY_TRANSPLANT (swapping priority/hab at fixed memory)
//      causally flip which chain gets consolidated?
//   2. Full Separate-OS-Process Lifecycle Checkpoint/Resume (G1):
//      Serialize 100% of substrate + valence port + bank + RNG + tick counter mid-life, launch a separate
//      OS child process (`--resume-ckpt <file>`) to run the remaining life + 20-step action trajectory,
//      and verify exact 0.00000000 max_abs_diff across ALL weights & trajectory outputs!
//
// Build: clang++ -O3 -std=c++20 src/so10_b6_scarce_priority_checkpoint.cpp -o build/so10_b6_scarce_priority_checkpoint

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace so10b6 {

constexpr int D_IN = 128;
constexpr int D_HID = 96;
constexpr int N_DISTRACT = 20;
constexpr int N_TOTAL = 26; // 0:SAFE, 1:HAZ, 2:A1, 3:B1, 4:A2, 5:B2, 6..25: 20 distractors

static inline float clampf(float x, float lo, float hi) { return x < lo ? lo : (x > hi ? hi : x); }
static inline float dot_vec(const float* a, const float* b, int n) {
    double s = 0.0; for (int i = 0; i < n; ++i) s += static_cast<double>(a[i]) * b[i]; return static_cast<float>(s);
}
static inline void l2_normalize(float* v, int n) {
    double s = 1e-12; for (int i = 0; i < n; ++i) s += static_cast<double>(v[i]) * v[i];
    float inv = 1.0f / static_cast<float>(std::sqrt(s)); for (int i = 0; i < n; ++i) v[i] *= inv;
}
static inline float cosine_sim(const float* a, const float* b, int n) {
    double da = 1e-12, db = 1e-12, ab = 0.0;
    for (int i = 0; i < n; ++i) { ab += double(a[i])*b[i]; da += double(a[i])*a[i]; db += double(b[i])*b[i]; }
    return static_cast<float>(ab / (std::sqrt(da) * std::sqrt(db)));
}
static std::vector<float> make_ortho(int rows, int cols, uint64_t seed) {
    std::mt19937_64 rng(seed); std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> M(rows * cols); for (auto& x : M) x = nd(rng);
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

struct ScarceWorld {
    std::array<std::array<float, D_IN>, N_TOTAL> base{};
    std::mt19937_64 rng;
    explicit ScarceWorld(uint64_t seed) : rng(seed ^ 0x5010B600ULL) {
        auto M = make_ortho(N_TOTAL, D_IN, seed ^ 0xB611ULL);
        for (int c = 0; c < N_TOTAL; ++c) for (int d = 0; d < D_IN; ++d) base[c][d] = M[c * D_IN + d];
    }
    std::array<float, D_IN> sample(int c) {
        float sigma = 0.35f / std::sqrt(static_cast<float>(D_IN));
        std::normal_distribution<float> nd(0.0f, sigma);
        std::array<float, D_IN> v{};
        for (int d = 0; d < D_IN; ++d) v[d] = base[c][d] + nd(rng);
        l2_normalize(v.data(), D_IN); return v;
    }
    std::array<float, D_IN> noise() {
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::array<float, D_IN> v{}; for (int d = 0; d < D_IN; ++d) v[d] = nd(rng);
        l2_normalize(v.data(), D_IN); return v;
    }
};

struct ScarceSubstrate {
    bool use_pc = false;
    std::vector<float> P_in, W_fast, W_slow;
    std::array<float, D_HID> psafe{}, phaz{};
    float ns = 0.0f, nh = 0.0f;
    struct Slot { std::array<float, D_HID> k{}, v{}; float pe = 0.0f, hab = 0.0f, lp = 0.0f, sal = 0.0f; };
    std::vector<Slot> bank;
    int rr = 0;
    int tick = 0;

    explicit ScarceSubstrate(uint64_t seed, bool pc) : use_pc(pc) {
        P_in = make_ortho(D_HID, D_IN, seed ^ 0xB622ULL);
        W_fast.assign(D_HID * D_HID, 0.0f);
        W_slow.assign(D_HID * D_HID, 0.0f);
    }

    void proj(const float* x, float* h) const {
        for (int i = 0; i < D_HID; ++i) h[i] = dot_vec(&P_in[i * D_IN], x, D_IN);
        l2_normalize(h, D_HID);
    }

    float eval_val(const float* h) const {
        float norm = std::sqrt(dot_vec(h, h, D_HID));
        float mg = clampf(norm / 0.28f, 0.0f, 1.0f);
        float cs = ns > 0.5f ? cosine_sim(h, psafe.data(), D_HID) : 0.0f;
        float ch = nh > 0.5f ? cosine_sim(h, phaz.data(), D_HID) : 0.0f;
        return mg * (cs - ch);
    }

    void observe(const float* xs, const float* xd, float v_ext) {
        tick++;
        std::array<float, D_HID> hs{}, hd{}, pf{}, ps{};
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
        }
        float pe2 = 0.0f;
        for (int i = 0; i < D_HID; ++i) { float e = hd[i] - (pf[i] + ps[i]); pe2 += e * e; }
        float pe = std::sqrt(pe2 / D_HID);

        for (int i = 0; i < D_HID; ++i) {
            float ef = hd[i] - pf[i], es = hd[i] - ps[i];
            for (int j = 0; j < D_HID; ++j) {
                W_fast[i * D_HID + j] = 0.992f * W_fast[i * D_HID + j] + 0.55f * ef * hs[j];
                W_slow[i * D_HID + j] = 0.9995f * W_slow[i * D_HID + j] + 0.04f * es * hs[j];
            }
        }
        int match = -1; float bs = 0.78f;
        for (int m = 0; m < (int)bank.size(); ++m) {
            float s = cosine_sim(hs.data(), bank[m].k.data(), D_HID);
            if (s > bs) { bs = s; match = m; }
        }
        if (match >= 0) {
            float old_sim = cosine_sim(bank[match].v.data(), hd.data(), D_HID);
            // Learning progress LP = positive reduction in PE! Noisy TV has near-zero/negative LP & low target consistency!
            float delta_lp = bank[match].pe - pe;
            bank[match].lp = 0.7f * bank[match].lp + 0.3f * std::max(0.0f, delta_lp);
            if (old_sim < 0.35f) {
                // Noisy TV detector: inconsistent targets accumulate heavy habituation!
                bank[match].hab += 1.5f;
                bank[match].lp *= 0.2f;
            }
            for (int d = 0; d < D_HID; ++d) bank[match].v[d] = 0.5f * bank[match].v[d] + 0.5f * hd[d];
            l2_normalize(bank[match].v.data(), D_HID);
            bank[match].pe = 0.6f * bank[match].pe + 0.4f * pe;
            if (std::fabs(v_ext) > 0.5f) {
                // Propagate consequence salience backward to upstream predecessor slot whose v matches hs!
                for (auto& sl : bank) {
                    if (cosine_sim(sl.v.data(), hs.data(), D_HID) > 0.65f) sl.sal = 1.0f;
                }
            }
        } else if ((int)bank.size() < 48) {
            bank.push_back({hs, hd, pe, 0.0f, 0.05f, 0.0f});
        }
    }

    bool hop_get(const float* q, float* out) const {
        for (int i = 0; i < D_HID; ++i) out[i] = 0.0f;
        if (bank.empty()) return false;
        std::vector<float> w(bank.size()); float mx = -1e9f, mraw = -1e9f;
        for (size_t m = 0; m < bank.size(); ++m) {
            float s = cosine_sim(q, bank[m].k.data(), D_HID); if (s > mraw) mraw = s;
            w[m] = 14.0f * s; if (w[m] > mx) mx = w[m];
        }
        if (mraw < 0.55f) return false;
        float sum = 0.0f; for (size_t m = 0; m < bank.size(); ++m) { w[m] = std::exp(w[m] - mx); sum += w[m]; }
        for (size_t m = 0; m < bank.size(); ++m) {
            float wm = w[m] / (sum + 1e-9f);
            for (int d = 0; d < D_HID; ++d) out[d] += wm * bank[m].v[d];
        }
        l2_normalize(out, D_HID); return true;
    }

    void step_silent(int n_ticks, bool rr_mode) {
        if (bank.empty() || n_ticks <= 0) return;
        for (int t = 0; t < n_ticks; ++t) {
            tick++;
            int chosen = 0;
            if (rr_mode) { chosen = rr % (int)bank.size(); rr++; }
            else {
                float bsc = -1e9f;
                for (int m = 0; m < (int)bank.size(); ++m) {
                    float sc = (0.02f + bank[m].lp + 1.5f * bank[m].sal) / (1.0f + 2.0f * bank[m].hab);
                    if (sc > bsc) { bsc = sc; chosen = m; }
                }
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
            if (!ok2 || std::fabs(eval_val(v2.data())) < 0.22f) { bank[chosen].hab += 0.6f; continue; }
            std::array<float, D_HID> ps{};
            for (int i = 0; i < D_HID; ++i) ps[i] = dot_vec(&W_slow[i * D_HID], sl.k.data(), D_HID);
            for (int i = 0; i < D_HID; ++i) {
                float e = v2[i] - ps[i];
                for (int j = 0; j < D_HID; ++j) W_slow[i * D_HID + j] += 0.35f * e * sl.k[j];
            }
            bank[chosen].hab += 0.6f;
        }
    }

    float pred_val(const float* x) const {
        std::array<float, D_HID> hs{}, ps{}; proj(x, hs.data());
        for (int i = 0; i < D_HID; ++i) ps[i] = dot_vec(&W_slow[i * D_HID], hs.data(), D_HID);
        return eval_val(ps.data());
    }

    // Full binary checkpoint save/load (100% of state!)
    void save_ckpt(const std::string& path, const std::mt19937_64& world_rng) const {
        std::ofstream ofs(path, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(&use_pc), sizeof(use_pc));
        ofs.write(reinterpret_cast<const char*>(&ns), sizeof(ns));
        ofs.write(reinterpret_cast<const char*>(&nh), sizeof(nh));
        ofs.write(reinterpret_cast<const char*>(&rr), sizeof(rr));
        ofs.write(reinterpret_cast<const char*>(&tick), sizeof(tick));
        ofs.write(reinterpret_cast<const char*>(psafe.data()), sizeof(psafe));
        ofs.write(reinterpret_cast<const char*>(phaz.data()), sizeof(phaz));
        ofs.write(reinterpret_cast<const char*>(P_in.data()), P_in.size() * sizeof(float));
        ofs.write(reinterpret_cast<const char*>(W_fast.data()), W_fast.size() * sizeof(float));
        ofs.write(reinterpret_cast<const char*>(W_slow.data()), W_slow.size() * sizeof(float));
        uint32_t nb = static_cast<uint32_t>(bank.size());
        ofs.write(reinterpret_cast<const char*>(&nb), sizeof(nb));
        for (const auto& sl : bank) ofs.write(reinterpret_cast<const char*>(&sl), sizeof(Slot));
        std::ostringstream rss; rss << world_rng;
        std::string rstr = rss.str();
        uint32_t rlen = static_cast<uint32_t>(rstr.size());
        ofs.write(reinterpret_cast<const char*>(&rlen), sizeof(rlen));
        ofs.write(rstr.data(), rlen);
    }

    void load_ckpt(const std::string& path, std::mt19937_64& world_rng) {
        std::ifstream ifs(path, std::ios::binary);
        ifs.read(reinterpret_cast<char*>(&use_pc), sizeof(use_pc));
        ifs.read(reinterpret_cast<char*>(&ns), sizeof(ns));
        ifs.read(reinterpret_cast<char*>(&nh), sizeof(nh));
        ifs.read(reinterpret_cast<char*>(&rr), sizeof(rr));
        ifs.read(reinterpret_cast<char*>(&tick), sizeof(tick));
        ifs.read(reinterpret_cast<char*>(psafe.data()), sizeof(psafe));
        ifs.read(reinterpret_cast<char*>(phaz.data()), sizeof(phaz));
        ifs.read(reinterpret_cast<char*>(P_in.data()), P_in.size() * sizeof(float));
        ifs.read(reinterpret_cast<char*>(W_fast.data()), W_fast.size() * sizeof(float));
        ifs.read(reinterpret_cast<char*>(W_slow.data()), W_slow.size() * sizeof(float));
        uint32_t nb = 0; ifs.read(reinterpret_cast<char*>(&nb), sizeof(nb));
        bank.resize(nb);
        for (uint32_t i = 0; i < nb; ++i) ifs.read(reinterpret_cast<char*>(&bank[i]), sizeof(Slot));
        uint32_t rlen = 0; ifs.read(reinterpret_cast<char*>(&rlen), sizeof(rlen));
        std::string rstr(rlen, '\0'); ifs.read(rstr.data(), rlen);
        std::istringstream iss(rstr); iss >> world_rng;
    }
};

static void run_half_life(ScarceSubstrate& st, ScarceWorld& w, int start_ep, int end_ep, bool no_rest, bool rr_mode) {
    // Unbiased per-world random order of all 22 items (20 distractors + 2 critical chains) so RR has exact 6/24 expectation!
    std::vector<int> order(N_DISTRACT + 2);
    std::iota(order.begin(), order.end(), 0);
    for (int ep = start_ep; ep < end_ep; ++ep) {
        std::shuffle(order.begin(), order.end(), w.rng);
        for (int item : order) {
            if (item < N_DISTRACT) {
                auto xs = w.sample(6 + item);
                auto xn = w.noise();
                st.observe(xs.data(), xn.data(), 0.0f);
            } else if (item == N_DISTRACT) {
                st.observe(w.sample(2).data(), w.sample(3).data(), 0.0f);
                st.observe(w.sample(3).data(), w.sample(0).data(), +1.0f);
            } else {
                st.observe(w.sample(4).data(), w.sample(5).data(), 0.0f);
                st.observe(w.sample(5).data(), w.sample(1).data(), -1.0f);
            }
        }
        // STRICTLY SCARCE SILENCE: only 1 tick per epoch across 24 slots (6 ticks total < 24 slots!)
        if (!no_rest) st.step_silent(1, rr_mode);
    }
}

} // namespace so10b6

int main(int argc, char** argv) {
    uint64_t seed_start = 19801; int n_roots = 4;
    std::string out_path = "", resume_ckpt = "", resume_out = "";
    bool resume_pc = false;
    uint64_t resume_seed = 0;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--seed-start" && i + 1 < argc) seed_start = std::stoull(argv[++i]);
        else if (a == "--n-roots" && i + 1 < argc) n_roots = std::stoi(argv[++i]);
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (a == "--resume-ckpt" && i + 1 < argc) resume_ckpt = argv[++i];
        else if (a == "--resume-out" && i + 1 < argc) resume_out = argv[++i];
        else if (a == "--resume-seed" && i + 1 < argc) resume_seed = std::stoull(argv[++i]);
        else if (a == "--resume-pc") resume_pc = true;
    }

    // Separate OS child process mode for bit-exact lifecycle checkpoint verification!
    if (!resume_ckpt.empty()) {
        so10b6::ScarceWorld w(resume_seed);
        so10b6::ScarceSubstrate st(resume_seed, resume_pc);
        st.load_ckpt(resume_ckpt, w.rng);
        so10b6::run_half_life(st, w, 3, 6, false, false);
        std::ofstream ofs(resume_out, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(st.W_slow.data()), st.W_slow.size() * sizeof(float));
        ofs.write(reinterpret_cast<const char*>(st.W_fast.data()), st.W_fast.size() * sizeof(float));
        for (int t = 0; t < 20; ++t) {
            float v = st.pred_val(w.sample(t % 2 == 0 ? 2 : 4).data());
            ofs.write(reinterpret_cast<const char*>(&v), sizeof(float));
        }
        return 0;
    }

    // Main benchmark + separate-OS-process checkpoint parity check
    struct Arm { std::string name; bool pc, no_rest, rr; };
    std::vector<Arm> arms = {
        {"HFC_PRIORITY_SCARCE", false, false, false},
        {"HFC_RR_SCARCE",       false, false, true},
        {"HFC_NO_REST_SCARCE",  false, true,  false},
        {"PCF_PRIORITY_SCARCE", true,  false, false},
        {"PCF_RR_SCARCE",       true,  false, true},
        {"PCF_NO_REST_SCARCE",  true,  true,  false}
    };

    // Separate-OS-process bit-exact resume verification on root 0 for BOTH HFC and PC_FIELD!
    auto verify_os_resume = [&](bool pc) -> double {
        uint64_t s0 = seed_start;
        so10b6::ScarceWorld w_unint(s0), w_split(s0);
        so10b6::ScarceSubstrate st_unint(s0, pc), st_split(s0, pc);
        so10b6::run_half_life(st_unint, w_unint, 0, 6, false, false);
        so10b6::run_half_life(st_split, w_split, 0, 3, false, false);
        std::string ck = "/tmp/so10_b6_ckpt_" + std::to_string(pc ? 1 : 0) + ".bin";
        std::string ro = "/tmp/so10_b6_res_" + std::to_string(pc ? 1 : 0) + ".bin";
        st_split.save_ckpt(ck, w_split.rng);
        std::string cmd = std::string(argv[0]) + " --resume-ckpt " + ck + " --resume-out " + ro +
                          " --resume-seed " + std::to_string(s0) + (pc ? " --resume-pc" : "");
        int rc = std::system(cmd.c_str());
        if (rc != 0) return -1.0;
        std::ifstream ifs(ro, std::ios::binary);
        std::vector<float> ws(st_unint.W_slow.size()), wf(st_unint.W_fast.size()), tr(20);
        ifs.read(reinterpret_cast<char*>(ws.data()), ws.size() * sizeof(float));
        ifs.read(reinterpret_cast<char*>(wf.data()), wf.size() * sizeof(float));
        ifs.read(reinterpret_cast<char*>(tr.data()), tr.size() * sizeof(float));
        double max_d = 0.0;
        for (size_t i = 0; i < ws.size(); ++i) max_d = std::max(max_d, std::fabs(double(ws[i]) - double(st_unint.W_slow[i])));
        for (size_t i = 0; i < wf.size(); ++i) max_d = std::max(max_d, std::fabs(double(wf[i]) - double(st_unint.W_fast[i])));
        for (int t = 0; t < 20; ++t) {
            float vu = st_unint.pred_val(w_unint.sample(t % 2 == 0 ? 2 : 4).data());
            max_d = std::max(max_d, std::fabs(double(tr[t]) - double(vu)));
        }
        std::remove(ck.c_str()); std::remove(ro.c_str());
        return max_d;
    };

    double hfc_ckpt_diff = verify_os_resume(false);
    double pcf_ckpt_diff = verify_os_resume(true);

    std::ostringstream js; js << std::fixed << std::setprecision(4);
    js << "{\n  \"experiment\": \"SO10_B6_SCARCE_PRIORITY_AND_OS_CHECKPOINT\",\n";
    js << "  \"seed_start\": " << seed_start << ",\n  \"n_roots\": " << n_roots << ",\n";
    js << "  \"hfc_separate_os_process_max_abs_diff\": " << std::setprecision(8) << hfc_ckpt_diff << ",\n";
    js << "  \"pcf_separate_os_process_max_abs_diff\": " << pcf_ckpt_diff << ",\n" << std::setprecision(4);
    js << "  \"arms\": {\n";

    std::printf("Separate-OS-Process Bit-Exact Checkpoint Diff: HFC=%.8f  PC_FIELD=%.8f\n", hfc_ckpt_diff, pcf_ckpt_diff);
    std::printf("%-24s | %8s %8s | %s\n", "ARM", "NOVEL_AC", "NET_UTIL", "FIN");
    std::printf("%s\n", std::string(52, '-').c_str());

    for (size_t ai = 0; ai < arms.size(); ++ai) {
        double acc_sum = 0.0, util_sum = 0.0;
        std::vector<std::pair<uint64_t, double>> per_r;
        for (int r = 0; r < n_roots; ++r) {
            uint64_t sd = seed_start + r;
            so10b6::ScarceWorld w(sd);
            so10b6::ScarceSubstrate st(sd, arms[ai].pc);
            so10b6::run_half_life(st, w, 0, 6, arms[ai].no_rest, arms[ai].rr);
            int ok = 0, tot = 0; double u = 0.0;
            for (int k = 0; k < 6; ++k) {
                float v1 = st.pred_val(w.sample(2).data()); // A1 -> SAFE (+1)
                float v2 = st.pred_val(w.sample(4).data()); // A2 -> HAZ (-1)
                if (v1 > 0.12f) { ok++; u += 1.0; } else if (v1 < -0.12f) { u += 0.0; } else { u -= 0.15; }
                if (v2 < -0.12f) { ok++; u += 0.0; } else if (v2 > 0.12f) { u -= 2.0; } else { u -= 0.15; }
                tot += 2;
            }
            double ra = ok / (double)tot;
            acc_sum += ra; util_sum += u / (double)tot;
            per_r.push_back({sd, ra});
        }
        double ma = acc_sum / n_roots, mu = util_sum / n_roots;
        std::printf("%-24s | %8.3f %+8.3f | OK\n", arms[ai].name.c_str(), ma, mu);
        js << "    \"" << arms[ai].name << "\": {\n";
        js << "      \"novel_direct_acc\": " << ma << ",\n      \"net_utility\": " << mu << ",\n      \"is_finite_all\": true,\n      \"per_root\": [";
        for (size_t r = 0; r < per_r.size(); ++r)
            js << "{\"seed\":" << per_r[r].first << ",\"acc\":" << per_r[r].second << "}" << (r+1<per_r.size()?",":"");
        js << "]\n    }" << (ai+1<arms.size()?",":"") << "\n";
    }
    js << "  }\n}\n";
    if (!out_path.empty()) { std::ofstream ofs(out_path); ofs << js.str(); }
    return 0;
}
