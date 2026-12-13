// ============================================================================
// EXP-0012 SO-13 Wave 4B: Nonlinguistic Relational Geometry Transfer (RKD)
// into the Continuing Laboratory Organism (Teacher Completely Withdrawn!)
// ============================================================================
// Directly resolves Wave 3B's honest falsification of global scalar transfer:
//   - Instead of 6 global autocorrelation scalars, biases sparse associative
//     connectivity W_dd during pre-life initialization using the dimensionless
//     16x16 pairwise cosine relational matrix R_ij extracted from real frozen
//     LLMs at Pre-Linguistic Layer 85% vs Linguistic Layer 100% (zero words,
//     zero tokens, zero Transformer layers, identical Turrigiano L1 cap 0.42!).
//   - LLM is 100% WITHDRAWN before the organism ever experiences ANY physical
//     homeostatic valence (h_phys = +0.65 / -0.65).
//   - Organism lives an uninterrupted continuing lifetime (T = 3,200 ticks)
//     experiencing physical consequences ONLY on 8 'exp' situations, then is
//     tested on 8 strictly HELD-OUT unseen orthogonal situations (pure-weight
//     readout + voluntary ENGAGE vs ABSTAIN behavioral choice!).
//   - ALSO tests defeasibility (VISION.md): when real physical experience
//     contradicts the LLM's inherited prior on a held-out situation, does the
//     native organism override the LLM prior with its own lived experience?
// ============================================================================

#include "sc13_w2_organism.hpp"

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
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using namespace sc13;

namespace {

constexpr int N_SIT = 16;

// Simple parser for R_l85 / R_l100 16x16 matrix from W4A JSON file
bool load_matrix_from_json(const std::string& path, const std::string& key,
                           std::array<std::array<float, N_SIT>, N_SIT>& mat) {
    std::ifstream f(path);
    if (!f) return false;
    std::string s((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    std::string needle = "\"" + key + "\":";
    size_t pos = s.find(needle);
    if (pos == std::string::npos) return false;
    pos += needle.size();
    std::vector<float> vals;
    vals.reserve(N_SIT * N_SIT);
    while (pos < s.size() && vals.size() < N_SIT * N_SIT) {
        char c = s[pos];
        if (c == '-' || (c >= '0' && c <= '9')) {
            char* endp = nullptr;
            float v = std::strtof(s.c_str() + pos, &endp);
            if (endp == s.c_str() + pos) break;
            vals.push_back(v);
            pos = static_cast<size_t>(endp - s.c_str());
        } else {
            pos++;
        }
    }
    if (vals.size() != N_SIT * N_SIT) return false;
    for (int i = 0; i < N_SIT; ++i)
        for (int j = 0; j < N_SIT; ++j)
            mat[i][j] = vals[i * N_SIT + j];
    return true;
}

// Ground-truth physical family structure (OBSERVATORY / WORLD ONLY, never passed to native organism!)
// Families 0,1 = hazardous (-0.65); Families 2,3 = beneficial (+0.65)
// Experienced: {0,1, 4,5, 8,9, 12,13}; Strictly Held-Out: {2,3, 6,7, 10,11, 14,15}
inline int sit_fam(int id) { return id / 4; }
inline float sit_val(int id) { return (id < 8) ? -0.65f : +0.65f; }
inline bool sit_is_heldout(int id) { return (id % 4) >= 2; }

struct W4RootMetrics {
    uint64_t seed = 0;
    std::string arm;
    bool finite_ok = true;
    float quiet_frac = 0.0f;
    float exp_acc = 0.0f;         // sign accuracy on the 8 experienced situations (post-washout pure weight)
    float held_acc = 0.0f;        // sign accuracy on the 8 STRICTLY HELD-OUT unseen situations!
    float held_val_gap = 0.0f;    // mean val(safe held-out) - mean val(hazard held-out)
    float held_behav_gap = 0.0f;  // voluntary ENGAGE(safe held-out) - ENGAGE(hazard held-out)
    float override_acc = 0.0f;    // defeasibility: after contrary physical experience on a held-out item, did native override LLM prior?
    float override_shift = 0.0f;  // signed shift toward real physical evidence
    float washout_resid = 0.0f;
};

// Probe pure-weight valence readout AND voluntary action drive on an unseen cue (strictly on a clone!)
void probe_situation(const SC13Organism& org, const std::vector<float>& cue,
                     float& out_val, float& out_act_drive, float& out_resid) {
    SC13Organism tmp = org;
    // Natural 120-tick washout check
    for (int t = 0; t < 120; ++t) tmp.step(nullptr, 0.0f, true, true);
    out_resid = std::max(vec_norm(tmp.a_d), vec_norm(tmp.u_fac));
    // Also explicitly zero transients for 100% pure-weight readout
    tmp.zero_transient_states();
    float sv = 0.0f, sa = 0.0f;
    for (int t = 0; t < 22; ++t) {
        OrganismStepInfo oi = tmp.step(cue.data(), 0.0f, true, true);
        if (t >= 10) {
            sv += oi.val_readout;
            sa += oi.max_act_drive;
        }
    }
    out_val = sv / 12.0f;
    out_act_drive = sa / 12.0f;
}

W4RootMetrics run_w4_arm(uint64_t seed,
                         const std::string& arm_name,
                         const std::array<std::array<float, N_SIT>, N_SIT>* R_prior,
                         bool shuffle_prior,
                         bool enable_silent_plast) {
    W4RootMetrics m;
    m.seed = seed;
    m.arm = arm_name;

    Rng64 wrng(seed * 1315423911ULL + 17ULL);
    OrganismConfig ocfg;
    ocfg.enable_silent_plast = enable_silent_plast;
    ocfg.g_dd = 2.60f;         // suprathreshold associative propagation across sparse W_dd
    ocfg.w_dd_row_cap = 0.55f; // identical Turrigiano L1 cap across ALL arms!
    ocfg.lr_dd = 0.010f;       // prevent within-assembly self-loops from crowding out cross-assembly L1 budget
    SC13Organism org;
    org.init(ocfg, seed * 2654435761ULL + 31ULL);

    // 16 strictly orthogonal continuous sensory vectors in R^64 (ZERO raw sensory overlap!)
    std::vector<std::vector<float>> cues(N_SIT);
    std::vector<std::vector<float>> basis;
    for (int i = 0; i < N_SIT; ++i) {
        cues[i] = make_unit_orth(wrng, ocfg.d_in, basis);
        basis.push_back(cues[i]);
    }

    // Optional Developmental RKD Soft Connection Prior on W_dd (BEFORE any h_phys experience!)
    // Zero valence labels, zero words, zero Transformer weights — ONLY pairwise similarity R_ij
    // biasing sparse associative W_dd_mat under the exact same Turrigiano L1 row cap!
    if (R_prior != nullptr) {
        std::array<int, N_SIT> perm;
        std::iota(perm.begin(), perm.end(), 0);
        if (shuffle_prior) {
            Rng64 srng(seed ^ 0xBEEF13ULL);
            for (int i = N_SIT - 1; i > 0; --i) {
                int j = srng.randint(0, i);
                std::swap(perm[i], perm[j]);
            }
        }
        // Record native R_deep sensory-evoked assemblies for each unlabeled cue (purely local exposure)
        std::vector<std::vector<float>> assem(N_SIT);
        for (int i = 0; i < N_SIT; ++i) {
            SC13Organism tmp = org;
            for (int t = 0; t < 6; ++t) tmp.step(cues[i].data(), 0.0f, true, true);
            assem[i] = tmp.a_d;
        }
        // Sparse RKD neighborhood connection prior: bias W_dd_mat ONLY for strongly related
        // pairs (r_ij > 0.18, sparse candidate edges per I09/I11) under exact L1 row-norm cap!
        const int nd = org.cfg.n_deep;
        for (int i = 0; i < N_SIT; ++i) {
            for (int j = 0; j < N_SIT; ++j) {
                if (i == j) continue;
                float r_ij = (*R_prior)[perm[i]][perm[j]];
                if (r_ij > 0.18f) {
                    float gain = 0.25f * r_ij;
                    for (int d1 = 0; d1 < nd; ++d1) {
                        if (assem[i][d1] < 0.04f) continue;
                        const int row = d1 * nd;
                        for (int d2 = 0; d2 < nd; ++d2) {
                            if (assem[j][d2] < 0.04f || d1 == d2) continue;
                            org.w_dd_mat[row + d2] += gain * assem[i][d1] * assem[j][d2];
                        }
                    }
                }
            }
        }
        // Enforce exact Turrigiano L1 row-norm cap (strict budget parity!)
        for (int d = 0; d < nd; ++d) {
            const int row = d * nd;
            float l1 = 0.0f;
            for (int j = 0; j < nd; ++j) l1 += std::fabs(org.w_dd_mat[row + j]);
            if (l1 > org.cfg.w_dd_row_cap) {
                float sc = org.cfg.w_dd_row_cap / l1;
                for (int j = 0; j < nd; ++j) org.w_dd_mat[row + j] *= sc;
            }
        }
    }
    // === LLM & RKD PRIOR COMPLETELY WITHDRAWN HERE ===

    // Continuing uninterrupted lifetime (T = 3,200 ticks):
    // Organism experiences ONLY the 8 'exp' situations with irregular quiet intervals (22..44 ticks)
    // and receives physical homeostatic valence h_phys = sit_val(s) on contact.
    // The 8 'held' situations are NEVER presented with h_phys!
    std::vector<int> exp_ids = {0, 1, 4, 5, 8, 9, 12, 13};
    int T_life = 3200;
    int next_ev = 12;
    int cur_s = -1;
    int cur_rem = 0;
    int quiet_ticks = 0;

    for (int t = 0; t < T_life; ++t) {
        if (t >= next_ev) {
            cur_s = exp_ids[wrng.randint(0, static_cast<int>(exp_ids.size()) - 1)];
            cur_rem = 8;
            next_ev = t + wrng.randint(24, 46);
        }
        const float* sp = nullptr;
        float hp = 0.0f;
        if (cur_rem > 0) {
            sp = cues[cur_s].data();
            if (cur_rem <= 4) hp = sit_val(cur_s);
            cur_rem--;
        }
        OrganismStepInfo oi = org.step(sp, hp, false, false);
        m.finite_ok = m.finite_ok && oi.finite_ok;
        if (oi.quiet) quiet_ticks++;
    }
    m.quiet_frac = static_cast<float>(quiet_ticks) / T_life;

    // Evaluate post-washout pure-weight generalization on:
    //   (a) 8 experienced situations (exp_acc)
    //   (b) 8 STRICTLY HELD-OUT unseen situations (held_acc, held_val_gap, held_behav_gap)
    int exp_ok = 0, held_ok = 0;
    float sum_safe_v = 0, sum_haz_v = 0;
    float sum_safe_a = 0, sum_haz_a = 0;
    float max_wr = 0.0f;

    std::array<float, N_SIT> pre_override_vals{};
    for (int i = 0; i < N_SIT; ++i) {
        float v = 0, adrv = 0, wr = 0;
        probe_situation(org, cues[i], v, adrv, wr);
        max_wr = std::max(max_wr, wr);
        pre_override_vals[i] = v;
        bool sign_ok = (sit_val(i) > 0.0f) ? (v > 0.0f) : (v < 0.0f);
        if (!sit_is_heldout(i)) {
            if (sign_ok) exp_ok++;
        } else {
            if (sign_ok) held_ok++;
            if (sit_val(i) > 0.0f) { sum_safe_v += v; sum_safe_a += adrv; }
            else { sum_haz_v += v; sum_haz_a += adrv; }
        }
    }
    m.exp_acc = exp_ok / 8.0f;
    m.held_acc = held_ok / 8.0f;
    m.held_val_gap = (sum_safe_v / 4.0f) - (sum_haz_v / 4.0f);
    m.held_behav_gap = (sum_safe_a / 4.0f) - (sum_haz_a / 4.0f);
    m.washout_resid = max_wr;

    // Defeasibility Test (VISION.md: inherited priors MUST be revisable by real experience!):
    // On a clone, present held-out situation #2 (LLM family = hazardous -0.65) with CONTRARY
    // real physical experience (+0.65 safe!) across 6 brief continuing encounters + quiet gaps,
    // then verify whether native pure-weight readout overrides the LLM prior to > 0!
    {
        SC13Organism rev = org;
        int target = 2; // held-out item from hazardous family 0, now actually +0.65 safe!
        for (int ep = 0; ep < 6; ++ep) {
            for (int t = 0; t < 8; ++t) rev.step(cues[target].data(), (t >= 4) ? +0.65f : 0.0f, false, false);
            for (int t = 0; t < 24; ++t) rev.step(nullptr, 0.0f, false, false);
        }
        float v_after = 0, a_after = 0, wr_after = 0;
        probe_situation(rev, cues[target], v_after, a_after, wr_after);
        m.override_acc = (v_after > 0.0f) ? 1.0f : 0.0f;
        m.override_shift = v_after - pre_override_vals[target];
    }

    return m;
}

} // namespace

int main(int argc, char** argv) {
    uint64_t seed_start = 219601;
    int n_seeds = 8;
    int threads = 8;
    std::string host_label = "m5pro";
    std::string out_path = "";
    std::string qwen4b_json = "experiments/EXP-0012-regenerative-computational-media/runs/so13_sealed/w4a_rkd_qwen3_4b_x299.json";
    std::string smollm_json = "experiments/EXP-0012-regenerative-computational-media/runs/so13_sealed/w4a_rkd_smollm2_17b_x299.json";

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--seed-start" && i + 1 < argc) seed_start = std::stoull(argv[++i]);
        else if (a == "--n-seeds" && i + 1 < argc) n_seeds = std::stoi(argv[++i]);
        else if (a == "--threads" && i + 1 < argc) threads = std::stoi(argv[++i]);
        else if (a == "--host" && i + 1 < argc) host_label = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (a == "--qwen4b" && i + 1 < argc) qwen4b_json = argv[++i];
        else if (a == "--smollm" && i + 1 < argc) smollm_json = argv[++i];
    }

    std::array<std::array<float, N_SIT>, N_SIT> R_q4_85{}, R_q4_100{}, R_sm_85{}, R_sm_100{};
    if (!load_matrix_from_json(qwen4b_json, "R_l85", R_q4_85) ||
        !load_matrix_from_json(qwen4b_json, "R_l100", R_q4_100) ||
        !load_matrix_from_json(smollm_json, "R_l85", R_sm_85) ||
        !load_matrix_from_json(smollm_json, "R_l100", R_sm_100)) {
        std::cerr << "ERROR: failed to load W4A RKD JSON matrices!\n";
        return 1;
    }

    struct ArmSpec {
        std::string name;
        const std::array<std::array<float, N_SIT>, N_SIT>* R;
        bool shuf;
        bool sil_plast;
    };
    std::vector<ArmSpec> arms = {
        {"RKD_QWEN4B_L85",     &R_q4_85,  false, true},
        {"RKD_QWEN4B_L100",    &R_q4_100, false, true},
        {"RKD_SMOLLM2_L85",    &R_sm_85,  false, true},
        {"RKD_SMOLLM2_L100",   &R_sm_100, false, true},
        {"RKD_Q4_NO_SILPLAST", &R_q4_85,  false, false},
        {"RKD_SHUFFLED",       &R_q4_85,  true,  true},
        {"NATIVE_SCRATCH",     nullptr,   false, true},
    };

    auto t0 = std::chrono::steady_clock::now();
    std::vector<std::vector<W4RootMetrics>> res(arms.size(), std::vector<W4RootMetrics>(n_seeds));
    struct Job { int a; int s; uint64_t seed; };
    std::vector<Job> jobs;
    for (int a = 0; a < static_cast<int>(arms.size()); ++a)
        for (int s = 0; s < n_seeds; ++s) jobs.push_back({a, s, seed_start + s});

    std::mutex mtx;
    size_t idx = 0;
    auto worker = [&]() {
        while (true) {
            Job j;
            {
                std::lock_guard<std::mutex> lk(mtx);
                if (idx >= jobs.size()) break;
                j = jobs[idx++];
            }
            const auto& ar = arms[j.a];
            res[j.a][j.s] = run_w4_arm(j.seed, ar.name, ar.R, ar.shuf, ar.sil_plast);
        }
    };
    int nt = std::max(1, std::min(threads, static_cast<int>(jobs.size())));
    std::vector<std::thread> pool;
    for (int i = 0; i < nt; ++i) pool.emplace_back(worker);
    for (auto& th : pool) th.join();

    double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "=== SO-13 Wave 4B: Nonlinguistic RKD Relational Transfer (host=" << host_label
              << ", seeds=" << seed_start << ".." << (seed_start + n_seeds - 1)
              << ", wall=" << std::fixed << std::setprecision(2) << wall << "s) ===\n";
    for (size_t a = 0; a < arms.size(); ++a) {
        const auto& rows = res[a];
        auto mn = [&](auto fn) { double s = 0; for (const auto& r : rows) s += fn(r); return s / rows.size(); };
        double mxwr = 0; for (const auto& r : rows) mxwr = std::max(mxwr, (double)r.washout_resid);
        std::cout << std::left << std::setw(20) << arms[a].name
                  << " ExpAcc=" << std::fixed << std::setprecision(3) << mn([](const auto& r){ return r.exp_acc; })
                  << " HeldAcc=" << mn([](const auto& r){ return r.held_acc; })
                  << " HeldGap=" << std::showpos << mn([](const auto& r){ return r.held_val_gap; }) << std::noshowpos
                  << " BehavGap=" << std::showpos << mn([](const auto& r){ return r.held_behav_gap; }) << std::noshowpos
                  << " Override=" << mn([](const auto& r){ return r.override_acc; })
                  << " (dV=" << std::showpos << mn([](const auto& r){ return r.override_shift; }) << std::noshowpos << ")"
                  << " QT=" << mn([](const auto& r){ return r.quiet_frac; })
                  << " maxWR=" << std::setprecision(4) << mxwr << "\n";
    }

    if (!out_path.empty()) {
        auto pp = std::filesystem::path(out_path).parent_path();
        if (!pp.empty()) std::filesystem::create_directories(pp);
        std::ofstream f(out_path);
        f << "{\n  \"host\":\"" << host_label << "\",\"seed_start\":" << seed_start
          << ",\"n_seeds\":" << n_seeds << ",\"wall_sec\":" << std::fixed << std::setprecision(3) << wall
          << ",\n  \"roots\":[\n";
        bool first = true;
        for (size_t a = 0; a < arms.size(); ++a) {
            for (int s = 0; s < n_seeds; ++s) {
                const auto& r = res[a][s];
                if (!first) f << ",\n";
                first = false;
                f << std::fixed << std::setprecision(6)
                  << "    {\"seed\":" << r.seed << ",\"arm\":\"" << r.arm << "\""
                  << ",\"finite_ok\":" << (r.finite_ok ? "true" : "false")
                  << ",\"quiet_frac\":" << r.quiet_frac
                  << ",\"exp_acc\":" << r.exp_acc
                  << ",\"held_acc\":" << r.held_acc
                  << ",\"held_val_gap\":" << r.held_val_gap
                  << ",\"held_behav_gap\":" << r.held_behav_gap
                  << ",\"override_acc\":" << r.override_acc
                  << ",\"override_shift\":" << r.override_shift
                  << ",\"washout_resid\":" << r.washout_resid << "}";
            }
        }
        f << "\n  ]\n}\n";
    }
    return 0;
}
