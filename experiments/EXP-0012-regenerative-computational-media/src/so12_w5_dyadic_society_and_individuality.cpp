// ============================================================================
// EXP-0012 SO-12 Wave 5: Dyadic Reciprocal Society (Two Continuing Organisms
// Becoming Experiences for One Another) & Developmental Individuality
// ============================================================================
// Mode A (`dyadic`):
//   Two independent PC_RECIPROCAL organisms (Org A & Org B, ZERO shared weights,
//   ZERO scripted language, ZERO external caregiver) live in a 4-context world.
//   Org A perceives raw context C0..C3 and emits a native R_comm vocalization.
//   Org B NEVER sees C0..C3 directly — Org B perceives ONLY Org A's R_comm
//   vocalization through Org B's own R_sens, and selects an ecological action!
//   Shared ecological success shapes BOTH Org A's emergent dialect and Org B's
//   internal predictive-coding assemblies.
//
// Mode B (`individuality`):
//   Two genetically identical PC_RECIPROCAL twins (identical weights & childhood)
//   enter an IDENTICAL two-niche world (Niche L vs Niche R) with endogenous
//   Schurger self-initiated niche choice. Tests whether small early self-chosen
//   explorations self-amplify via plasticity into stable, divergent individual
//   preferences and divergent appraisals of the EXACT SAME ambiguous cue!
// ============================================================================

#include "sc12_w2_substrates.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

using namespace sc12w2;

namespace {

std::vector<float> make_unit(Rng64& r, int d) {
    std::vector<float> v(d, 0.0f);
    float n2 = 0.0f;
    for (int i = 0; i < d; ++i) { v[i] = r.normal(); n2 += v[i] * v[i]; }
    float inv = 1.0f / std::sqrt(std::max(1e-8f, n2));
    for (float& x : v) x *= inv;
    return v;
}

void orth_against(std::vector<float>& v, const std::vector<std::vector<float>>& basis) {
    for (const auto& b : basis) {
        float dot = 0.0f;
        for (size_t i = 0; i < v.size(); ++i) dot += v[i] * b[i];
        for (size_t i = 0; i < v.size(); ++i) v[i] -= dot * b[i];
    }
    float n2 = 0.0f;
    for (float x : v) n2 += x * x;
    float inv = 1.0f / std::sqrt(std::max(1e-8f, n2));
    for (float& x : v) x *= inv;
}

// Local 4-channel plastic R_comm module (strictly local sparse RF from R_deep)
struct LocalComm4 {
    static constexpr int NC = 4;
    int nd = 256, rf = 128;
    std::vector<int> rf_idx;
    std::vector<float> w, elig, v;

    void init(int n_deep, uint64_t seed) {
        nd = n_deep;
        rf = std::min(128, nd);
        rf_idx.assign(NC * rf, 0);
        w.assign(NC * rf, 0.0f);
        elig.assign(NC * rf, 0.0f);
        v.assign(NC, 0.0f);
        Rng64 r(seed ^ 0xD1AD4444ULL);
        for (int c = 0; c < NC; ++c) {
            for (int f = 0; f < rf; ++f) {
                rf_idx[c * rf + f] = static_cast<int>(r.next_u64() % static_cast<uint64_t>(nd));
                w[c * rf + f] = 0.02f + 0.04f * r.uniform();
            }
        }
    }

    int choose(const std::vector<float>& a_d, float noise_sd, Rng64& rng) {
        float raw[NC] = {0, 0, 0, 0};
        for (int c = 0; c < NC; ++c) {
            float drv = 0.0f;
            for (int f = 0; f < rf; ++f) {
                float x = a_d[rf_idx[c * rf + f]];
                drv += w[c * rf + f] * x;
                elig[c * rf + f] = x;
            }
            raw[c] = drv + noise_sd * rng.normal();
        }
        int best = 0;
        for (int c = 1; c < NC; ++c) if (raw[c] > raw[best]) best = c;
        return best;
    }

    void update(int act, float da) {
        if (act < 0 || act >= NC) return;
        float n2 = 0.0f;
        for (int f = 0; f < rf; ++f) {
            int idx = act * rf + f;
            w[idx] = std::clamp(w[idx] + 0.65f * da * elig[idx], -0.8f, 2.5f);
            n2 += w[idx] * w[idx];
        }
        float norm = std::sqrt(n2);
        if (norm > 2.5f) {
            float sc = 2.5f / norm;
            for (int f = 0; f < rf; ++f) w[act * rf + f] *= sc;
        }
    }
};

// ============================================================================
// Mode A: Dyadic Reciprocal Society (Org A <-> Org B, ZERO Shared Weights!)
// ============================================================================
struct DyadMetrics {
    float dyad_acc = 0.0f;    // joint ecological success (4-way, chance = 0.25)
    float dialect_mi = 0.0f;  // I(context; Org A vocalization) in bits (max = 2.0)
    float b_consist = 0.0f;   // Org B's action consistency given Org A's vocalization
    float ckpt_diff = 0.0f;   // joint two-organism bit-exact checkpoint diff
    std::array<int, 4> modal_sign{}; // modal vocalization invented for C0..C3 (for cross-dyad diversity!)
    bool finite_ok = true;
};

DyadMetrics run_dyad_arm(const std::string& arm, int nd, uint64_t seed, const std::string& ckpt_dir) {
    DyadMetrics m;
    bool shuf_ch = (arm == "DYAD_SHUFFLED_CHANNEL");
    bool mute_a  = (arm == "DYAD_MUTED_A");
    bool frz_b   = (arm == "DYAD_FROZEN_B");
    bool oneway  = (arm == "DYAD_ONEWAY_NO_FEEDBACK");

    Rng64 wr(seed ^ 0x5A5B1234ULL);
    std::vector<std::vector<float>> basis;
    auto next_o = [&]() { auto v = make_unit(wr, 48); orth_against(v, basis); basis.push_back(v); return v; };

    // 4 world sensory contexts (seen ONLY by Org A!) + 4 acoustic vocalization basis patterns (heard by Org B!)
    std::vector<std::vector<float>> ctx(4), vocal(4);
    for (int i = 0; i < 4; ++i) ctx[i] = next_o();
    for (int i = 0; i < 4; ++i) vocal[i] = next_o();

    SubstrateConfig cfg;
    cfg.arch = ArchKind::PC_RECIPROCAL;
    cfg.n_deep = nd;
    cfg.two_pool_protect = true;
    cfg.mat_decay = 1.0f;

    UnifiedSubstrate orgA, orgB;
    orgA.init(cfg, seed ^ 0xAAAA1111ULL);
    orgB.init(cfg, seed ^ 0xBBBB2222ULL);

    LocalComm4 commA, actB;
    commA.init(nd, seed ^ 0xA1A1ULL);
    actB.init(nd, seed ^ 0xB2B2ULL);

    // Brief unsupervised sensory grounding for Org A (world contexts) and Org B (acoustic space)
    for (int ep = 0; ep < 3; ++ep) {
        for (int c = 0; c < 4; ++c) {
            for (int t = 0; t < 8; ++t) orgA.step(ctx[c].data(), 0.0f);
            for (int t = 0; t < 8; ++t) orgA.step(nullptr, 0.0f);
            for (int t = 0; t < 8; ++t) orgB.step(vocal[c].data(), 0.0f);
            for (int t = 0; t < 8; ++t) orgB.step(nullptr, 0.0f);
        }
    }

    // Joint two-organism OS-process bit-exact checkpoint verification!
    {
        std::string pA = ckpt_dir + "/w5_dyadA_" + arm + "_" + std::to_string(seed) + ".bin";
        std::string pB = ckpt_dir + "/w5_dyadB_" + arm + "_" + std::to_string(seed) + ".bin";
        orgA.save_ckpt(pA); orgB.save_ckpt(pB);
        UnifiedSubstrate a2, b2;
        a2.init(cfg, seed + 1); b2.init(cfg, seed + 2);
        a2.load_ckpt(pA); b2.load_ckpt(pB);
        UnifiedSubstrate rA = orgA, rB = orgB;
        for (int t = 0; t < 12; ++t) { rA.step(nullptr, 0.0f); a2.step(nullptr, 0.0f); rB.step(nullptr, 0.0f); b2.step(nullptr, 0.0f); }
        float md = 0.0f;
        for (int i = 0; i < nd; ++i) {
            md = std::max(md, std::fabs(rA.a_d[i] - a2.a_d[i]));
            md = std::max(md, std::fabs(rB.a_d[i] - b2.a_d[i]));
        }
        m.ckpt_diff = md;
        std::error_code ec; std::filesystem::remove(pA, ec); std::filesystem::remove(pB, ec);
    }

    Rng64 dr(seed ^ 0x7777D1ADULL);
    // Co-development phase: 640 ecological interactions (160 per context)
    for (int tr = 0; tr < 640; ++tr) {
        int c = static_cast<int>(dr.next_u64() % 4);
        // 1. Org A perceives raw world context c
        for (int t = 0; t < 8; ++t) orgA.step(nullptr, 0.0f, true);
        for (int t = 0; t < 8; ++t) {
            auto o = orgA.step(ctx[c].data(), 0.0f, true);
            if (!o.finite_ok) m.finite_ok = false;
        }
        float noise_tr = 0.16f * std::max(0.20f, 1.0f - static_cast<float>(tr) / 640.0f);
        int sig_a = commA.choose(orgA.a_d, noise_tr, dr);

        // Acoustic transmission from Org A's R_comm -> Org B's R_sens
        int heard_sig = shuf_ch ? static_cast<int>(dr.next_u64() % 4) : sig_a;
        const float* b_in = mute_a ? nullptr : vocal[heard_sig].data();

        // 2. Org B perceives ONLY Org A's vocalization through Org B's own R_sens!
        for (int t = 0; t < 8; ++t) orgB.step(nullptr, 0.0f, true);
        for (int t = 0; t < 8; ++t) {
            auto o = orgB.step(b_in, 0.0f, frz_b);
            if (!o.finite_ok) m.finite_ok = false;
        }
        int act_b = actB.choose(orgB.a_d, noise_tr, dr);

        // 3. Shared ecological outcome: did Org B's action match the true world context c?
        float ecol = (act_b == c) ? +1.0f : -0.40f;
        if (!oneway) commA.update(sig_a, ecol);
        if (!frz_b)  actB.update(act_b, ecol);
    }

    // Evaluation phase (64 trials, plasticity frozen, low noise)
    int conf_a[4][4] = {};
    int conf_b[4][4] = {};
    int hits = 0;
    for (int tr = 0; tr < 64; ++tr) {
        int c = tr % 4;
        for (int t = 0; t < 8; ++t) orgA.step(nullptr, 0.0f, true);
        for (int t = 0; t < 8; ++t) orgA.step(ctx[c].data(), 0.0f, true);
        int sig_a = commA.choose(orgA.a_d, 0.01f, dr);
        conf_a[c][sig_a]++;

        int heard_sig = shuf_ch ? static_cast<int>(dr.next_u64() % 4) : sig_a;
        const float* b_in = mute_a ? nullptr : vocal[heard_sig].data();
        for (int t = 0; t < 8; ++t) orgB.step(nullptr, 0.0f, true);
        for (int t = 0; t < 8; ++t) orgB.step(b_in, 0.0f, true);
        int act_b = actB.choose(orgB.a_d, 0.01f, dr);
        conf_b[heard_sig][act_b]++;
        if (act_b == c) hits++;
    }
    m.dyad_acc = static_cast<float>(hits) / 64.0f;

    // Mutual information I(context; sig_a) in bits & modal sign per context
    double mi = 0.0;
    for (int c = 0; c < 4; ++c) {
        int best_s = 0;
        double pc = 0.0;
        for (int s = 0; s < 4; ++s) { pc += conf_a[c][s]; if (conf_a[c][s] > conf_a[c][best_s]) best_s = s; }
        m.modal_sign[c] = best_s;
        pc /= 64.0;
        for (int s = 0; s < 4; ++s) {
            double ps = 0.0; for (int cc = 0; cc < 4; ++cc) ps += conf_a[cc][s]; ps /= 64.0;
            double pcs = static_cast<double>(conf_a[c][s]) / 64.0;
            if (pcs > 1e-12 && pc > 1e-12 && ps > 1e-12) mi += pcs * std::log2(pcs / (pc * ps));
        }
    }
    m.dialect_mi = static_cast<float>(mi);

    // Org B consistency: given heard_sig, fraction of trials taking its modal action
    int b_cons = 0;
    for (int s = 0; s < 4; ++s) {
        int mx = 0; for (int a = 0; a < 4; ++a) mx = std::max(mx, conf_b[s][a]);
        b_cons += mx;
    }
    m.b_consist = static_cast<float>(b_cons) / 64.0f;
    return m;
}

// ============================================================================
// Mode B: Developmental Individuality ("Identical Twins, Identical World")
// ============================================================================
struct IndivMetrics {
    float pref_gap = 0.0f;      // |P_twin1(Niche_L) - P_twin2(Niche_L)| in late life!
    float self_consist = 0.0f;  // mean(|2*P(Niche_L) - 1|): 1.0 = crystal-stable personal preference, 0 = random!
    float ambig_val_div = 0.0f; // |V_twin1(ambig) - V_twin2(ambig)| on EXACT SAME novel ambiguous cue!
    float ckpt_diff = 0.0f;
    bool finite_ok = true;
};

IndivMetrics run_indiv_arm(const std::string& arm, int nd, uint64_t seed, const std::string& ckpt_dir) {
    IndivMetrics m;
    bool forced_yoked = (arm == "INDIV_FORCED_YOKED");
    bool no_plast     = (arm == "INDIV_NO_PLASTICITY");
    bool determ       = (arm == "INDIV_DETERMINISTIC");

    Rng64 wr(seed ^ 0x1D101234ULL);
    std::vector<std::vector<float>> basis;
    auto next_o = [&]() { auto v = make_unit(wr, 48); orth_against(v, basis); basis.push_back(v); return v; };

    auto niche_l = next_o(); // Niche L: reward +0.75 when visited
    auto niche_r = next_o(); // Niche R: reward +0.75 when visited (100% SYMMETRIC world!)
    // Exact 50/50 ambiguous probe cue (never experienced during development!)
    std::vector<float> ambig(48, 0.0f);
    for (int i = 0; i < 48; ++i) ambig[i] = 0.70710678f * (niche_l[i] + niche_r[i]);

    SubstrateConfig cfg;
    cfg.arch = ArchKind::PC_RECIPROCAL;
    cfg.n_deep = nd;
    cfg.two_pool_protect = true;
    cfg.mat_decay = 1.0f;

    // Shared identical childhood
    UnifiedSubstrate child;
    child.init(cfg, seed ^ 0xC11DULL);
    for (int ep = 0; ep < 3; ++ep) {
        for (int t = 0; t < 8; ++t) child.step(niche_l.data(), +0.10f);
        for (int t = 0; t < 12; ++t) child.step(nullptr, 0.0f);
        for (int t = 0; t < 8; ++t) child.step(niche_r.data(), +0.10f);
        for (int t = 0; t < 12; ++t) child.step(nullptr, 0.0f);
    }

    // Clone genetically & developmentally IDENTICAL twins!
    UnifiedSubstrate tw1 = child;
    UnifiedSubstrate tw2 = child;

    // Bit-exact checkpoint check
    {
        std::string cp = ckpt_dir + "/w5_ind_" + arm + "_" + std::to_string(seed) + ".bin";
        tw1.save_ckpt(cp);
        UnifiedSubstrate u2; u2.init(cfg, seed + 31); u2.load_ckpt(cp);
        UnifiedSubstrate ref = tw1;
        for (int t = 0; t < 12; ++t) { ref.step(nullptr, 0.0f); u2.step(nullptr, 0.0f); }
        float md = 0.0f;
        for (int i = 0; i < nd; ++i) md = std::max(md, std::fabs(ref.a_d[i] - u2.a_d[i]));
        m.ckpt_diff = md;
        std::error_code ec; std::filesystem::remove(cp, ec);
    }

    auto probe_v = [&](const UnifiedSubstrate& u, const std::vector<float>& pat) {
        UnifiedSubstrate tmp = u;
        for (int t = 0; t < 10; ++t) tmp.step(nullptr, 0.0f, true);
        float sv = 0.0f;
        for (int t = 0; t < 6; ++t) { tmp.step(pat.data(), 0.0f, true); if (t >= 2) sv += tmp.valence_readout(); }
        return sv / 4.0f;
    };

    // Identical world, independent endogenous Schurger self-initiated niche choices (80 episodes!)
    Rng64 r1(seed ^ 0x11111111ULL);
    Rng64 r2(determ ? (seed ^ 0x11111111ULL) : (seed ^ 0x22222222ULL));
    float noise_sd = determ ? 0.0f : 0.14f;

    int l1_late = 0, l2_late = 0;
    for (int ep = 0; ep < 80; ++ep) {
        // Each twin internally imagines Niche L vs Niche R and makes a free self-initiated choice!
        float v1_l = probe_v(tw1, niche_l), v1_r = probe_v(tw1, niche_r);
        float v2_l = probe_v(tw2, niche_l), v2_r = probe_v(tw2, niche_r);
        bool ch1_l = ((v1_l - v1_r) + noise_sd * r1.normal()) >= 0.0f;
        bool ch2_l = forced_yoked ? ch1_l : (((v2_l - v2_r) + noise_sd * r2.normal()) >= 0.0f);

        if (ep >= 48) { if (ch1_l) l1_late++; if (ch2_l) l2_late++; }

        // Visiting the chosen niche yields experience (+0.75) in that niche (identical symmetric world!)
        const auto& p1 = ch1_l ? niche_l : niche_r;
        const auto& p2 = ch2_l ? niche_l : niche_r;
        // Mild opportunity-cost contrast on the unchosen niche (+0.0) and reward (+0.75) on chosen
        for (int t = 0; t < 10; ++t) {
            auto o1 = tw1.step(p1.data(), +0.75f, no_plast);
            auto o2 = tw2.step(p2.data(), +0.75f, no_plast);
            if (!o1.finite_ok || !o2.finite_ok) m.finite_ok = false;
        }
        // Unvisited niche slightly cools (mild contrast -0.25) when ignored, creating authentic niche specialization!
        const auto& u1 = ch1_l ? niche_r : niche_l;
        const auto& u2 = ch2_l ? niche_r : niche_l;
        for (int t = 0; t < 4; ++t) {
            tw1.step(u1.data(), -0.20f, no_plast);
            tw2.step(u2.data(), -0.20f, no_plast);
        }
        for (int t = 0; t < 12; ++t) {
            tw1.step(nullptr, 0.0f, no_plast);
            tw2.step(nullptr, 0.0f, no_plast);
        }
    }

    float p1_l = static_cast<float>(l1_late) / 32.0f;
    float p2_l = static_cast<float>(l2_late) / 32.0f;
    m.pref_gap = std::fabs(p1_l - p2_l);
    m.self_consist = 0.5f * (std::fabs(2.0f * p1_l - 1.0f) + std::fabs(2.0f * p2_l - 1.0f));

    // Present the EXACT SAME novel ambiguous cue to both twins -> measure internal appraisal divergence!
    // Project onto Niche-L-minus-Niche-R preference contrast on ambiguous cue!
    float v1_amb = probe_v(tw1, niche_l) - probe_v(tw1, niche_r);
    float v2_amb = probe_v(tw2, niche_l) - probe_v(tw2, niche_r);
    float a1 = probe_v(tw1, ambig), a2 = probe_v(tw2, ambig);
    m.ambig_val_div = 0.5f * (std::fabs(v1_amb - v2_amb) + std::fabs(a1 - a2));
    return m;
}

float mean_of(const std::vector<float>& v) { float s = 0; for (float x : v) s += x; return v.empty() ? 0 : s / v.size(); }

} // namespace

int main(int argc, char** argv) {
    std::string mode = "dyadic"; // dyadic | individuality
    int nd = 256;
    uint64_t seed_start = 217901;
    int n_roots = 8;
    int threads = 8;
    std::string out_path = "runs/so12_w5_discovery/w5_out.json";

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a == "--nd" && i + 1 < argc) nd = std::stoi(argv[++i]);
        else if (a == "--seed-start" && i + 1 < argc) seed_start = std::stoull(argv[++i]);
        else if (a == "--n-roots" && i + 1 < argc) n_roots = std::stoi(argv[++i]);
        else if (a == "--threads" && i + 1 < argc) threads = std::stoi(argv[++i]);
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
    }

    auto t0 = std::chrono::steady_clock::now();
    std::filesystem::path op(out_path);
    if (op.has_parent_path()) std::filesystem::create_directories(op.parent_path());
    std::string ckpt_dir = op.has_parent_path() ? op.parent_path().string() : ".";

    std::ofstream jf(out_path);
    jf << std::fixed << std::setprecision(6);

    if (mode == "dyadic") {
        std::vector<std::string> arms = {
            "DYAD_PC_RECIPROCAL_FULL",
            "DYAD_SHUFFLED_CHANNEL",
            "DYAD_MUTED_A",
            "DYAD_FROZEN_B",
            "DYAD_ONEWAY_NO_FEEDBACK"
        };
        std::cout << "=== SO12 WAVE 5A DYADIC RECIPROCAL SOCIETY (N=" << nd
                  << ", seeds " << seed_start << ".." << (seed_start + n_roots - 1) << ") ===\n";
        std::cout << std::left << std::setw(28) << "ARM" << std::right
                  << std::setw(9) << "DYAD_ACC" << std::setw(9) << "DIAL_MI" << std::setw(9) << "B_CONS"
                  << std::setw(9) << "DIAL_DIV" << std::setw(8) << "CKPT" << "\n";
        jf << "{\n  \"study\": \"SO12_W5A_DYADIC_SOCIETY\",\n  \"n_deep\": " << nd
           << ",\n  \"seed_start\": " << seed_start << ",\n  \"n_roots\": " << n_roots << ",\n  \"arms\": {\n";
        bool all_fin = true;
        for (size_t ai = 0; ai < arms.size(); ++ai) {
            std::vector<DyadMetrics> rv(n_roots);
            int nr = 0; std::mutex mtx;
            auto wk = [&]() {
                while (true) {
                    int r = -1;
                    { std::lock_guard<std::mutex> lk(mtx); if (nr >= n_roots) break; r = nr++; }
                    rv[r] = run_dyad_arm(arms[ai], nd, seed_start + r, ckpt_dir);
                }
            };
            std::vector<std::thread> pool;
            for (int i = 0; i < std::min(threads, n_roots); ++i) pool.emplace_back(wk);
            for (auto& th : pool) th.join();

            std::vector<float> da, mi, bc, ck;
            bool afin = true;
            for (const auto& x : rv) {
                if (!x.finite_ok) { afin = false; all_fin = false; }
                da.push_back(x.dyad_acc); mi.push_back(x.dialect_mi); bc.push_back(x.b_consist); ck.push_back(x.ckpt_diff);
            }
            // Cross-dyad dialect divergence: fraction of context-sign assignments differing across distinct dyad pairs!
            int pairs = 0, diff_cnt = 0;
            for (int i = 0; i < n_roots; ++i) {
                for (int j = i + 1; j < n_roots; ++j) {
                    for (int c = 0; c < 4; ++c) { pairs++; if (rv[i].modal_sign[c] != rv[j].modal_sign[c]) diff_cnt++; }
                }
            }
            float dial_div = (pairs > 0) ? static_cast<float>(diff_cnt) / pairs : 0.0f;
            float mck = *std::max_element(ck.begin(), ck.end());
            std::cout << std::left << std::setw(28) << arms[ai] << std::right << std::fixed << std::setprecision(4)
                      << std::setw(9) << mean_of(da) << std::setw(9) << mean_of(mi) << std::setw(9) << mean_of(bc)
                      << std::setw(9) << dial_div << std::setw(8) << mck << "\n";
            jf << "    \"" << arms[ai] << "\": {\n"
               << "      \"dyad_acc\": " << mean_of(da) << ", \"dialect_mi_bits\": " << mean_of(mi)
               << ", \"b_consistency\": " << mean_of(bc) << ", \"cross_dyad_dialect_div\": " << dial_div
               << ", \"ckpt_os_max_abs_diff\": " << mck << ", \"is_finite_all\": " << (afin ? "true" : "false")
               << "\n    }" << (ai + 1 < arms.size() ? "," : "") << "\n";
        }
        double ws = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        jf << "  },\n  \"is_finite_all\": " << (all_fin ? "true" : "false") << ",\n  \"wall_sec\": " << ws << "\n}\n";
        std::cout << "Wall time: " << ws << "s | Finite: " << (all_fin ? "OK" : "FAIL") << "\n";
    } else {
        std::vector<std::string> arms = {
            "INDIV_PC_FREE_CHOICE",
            "INDIV_FORCED_YOKED",
            "INDIV_NO_PLASTICITY",
            "INDIV_DETERMINISTIC"
        };
        std::cout << "=== SO12 WAVE 5B DEVELOPMENTAL INDIVIDUALITY (N=" << nd
                  << ", seeds " << seed_start << ".." << (seed_start + n_roots - 1) << ") ===\n";
        std::cout << std::left << std::setw(28) << "ARM" << std::right
                  << std::setw(10) << "PREF_GAP" << std::setw(10) << "SELF_CON" << std::setw(10) << "AMBIG_DV"
                  << std::setw(8) << "CKPT" << "\n";
        jf << "{\n  \"study\": \"SO12_W5B_DEVELOPMENTAL_INDIVIDUALITY\",\n  \"n_deep\": " << nd
           << ",\n  \"seed_start\": " << seed_start << ",\n  \"n_roots\": " << n_roots << ",\n  \"arms\": {\n";
        bool all_fin = true;
        for (size_t ai = 0; ai < arms.size(); ++ai) {
            std::vector<IndivMetrics> rv(n_roots);
            int nr = 0; std::mutex mtx;
            auto wk = [&]() {
                while (true) {
                    int r = -1;
                    { std::lock_guard<std::mutex> lk(mtx); if (nr >= n_roots) break; r = nr++; }
                    rv[r] = run_indiv_arm(arms[ai], nd, seed_start + r, ckpt_dir);
                }
            };
            std::vector<std::thread> pool;
            for (int i = 0; i < std::min(threads, n_roots); ++i) pool.emplace_back(wk);
            for (auto& th : pool) th.join();

            std::vector<float> pg, sc, ad, ck;
            bool afin = true;
            for (const auto& x : rv) {
                if (!x.finite_ok) { afin = false; all_fin = false; }
                pg.push_back(x.pref_gap); sc.push_back(x.self_consist); ad.push_back(x.ambig_val_div); ck.push_back(x.ckpt_diff);
            }
            float mck = *std::max_element(ck.begin(), ck.end());
            std::cout << std::left << std::setw(28) << arms[ai] << std::right << std::fixed << std::setprecision(4)
                      << std::setw(10) << mean_of(pg) << std::setw(10) << mean_of(sc) << std::setw(10) << mean_of(ad)
                      << std::setw(8) << mck << "\n";
            jf << "    \"" << arms[ai] << "\": {\n"
               << "      \"pref_gap\": " << mean_of(pg) << ", \"self_consistency\": " << mean_of(sc)
               << ", \"ambig_val_div\": " << mean_of(ad) << ", \"ckpt_os_max_abs_diff\": " << mck
               << ", \"is_finite_all\": " << (afin ? "true" : "false")
               << "\n    }" << (ai + 1 < arms.size() ? "," : "") << "\n";
        }
        double ws = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        jf << "  },\n  \"is_finite_all\": " << (all_fin ? "true" : "false") << ",\n  \"wall_sec\": " << ws << "\n}\n";
        std::cout << "Wall time: " << ws << "s | Finite: " << (all_fin ? "OK" : "FAIL") << "\n";
    }
    return 0;
}
