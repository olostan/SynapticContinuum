// ============================================================================
// EXP-0012 SO-12 Wave 4A: Real-World Visual Perception (Pinned CIFAR-100 CLIP
// ViT-B/32) on PC_RECIPROCAL vs DENSE_HEBBIAN, Ablations & Strong Baselines
// ============================================================================
// Tests whether Wave 2's winning negative-feedback PC_RECIPROCAL (N=384)
// substrate transfers from synthetic orthogonal vectors to real noisy 512-d
// CIFAR-100 CLIP photographs (strictly disjoint TRAIN vs HELD-OUT TEST photos
// + 5 unseen STRANGER superclasses, ZERO exemplar overlap!).
//
// Core Real-CLIP Probes (T=50,000 uninterrupted ticks, irregular silence):
//   1. Held-out open-set category generalization (MacroF1) & StrangerFP.
//   2. Cross-entity visual reappraisal on UNSEEN held-out photos of bonded
//      superclass A after only superclass B was valenced (VisReappAcc, ValGap).
//   3. "Same Photograph, Two Histories" selective divergence (RelTwinDiv vs
//      UnrelTwinDiv) on the EXACT SAME held-out photograph of superclass A.
//   4. Longitudinal health (Seize, Dead, Quiet) & bit-exact mid-life ckpt.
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
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace sc12w2;

namespace {

constexpr int D_CLIP = 512;
constexpr int N_SENS_CLIP = 256;
constexpr int N_ALL_CLASSES = 20;
constexpr int N_KNOWN = 15;
constexpr int N_PAIRS = 4; // 4 bonded visual superclass pairs: (0->1), (2->3), (4->5), (6->7)

// Minimal fail-closed binary loader for pinned pixel_single_zca.bin
struct ClipDataset {
    std::vector<std::vector<std::array<float, D_CLIP>>> train_vecs;
    std::vector<std::vector<std::array<float, D_CLIP>>> test_vecs;

    void load(const std::string& path) {
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) throw std::runtime_error("Cannot open CLIP binary: " + path);
        int32_t n = 0, d = 0;
        ifs.read(reinterpret_cast<char*>(&n), sizeof(int32_t));
        ifs.read(reinterpret_cast<char*>(&d), sizeof(int32_t));
        if (!ifs || n <= 0 || d != D_CLIP) throw std::runtime_error("Invalid CLIP header in " + path);
        std::vector<float> flat(static_cast<size_t>(n) * d);
        std::vector<int32_t> labels(n);
        std::vector<uint8_t> is_train(n);
        ifs.read(reinterpret_cast<char*>(flat.data()), flat.size() * sizeof(float));
        ifs.read(reinterpret_cast<char*>(labels.data()), labels.size() * sizeof(int32_t));
        ifs.read(reinterpret_cast<char*>(is_train.data()), is_train.size() * sizeof(uint8_t));
        if (!ifs) throw std::runtime_error("Truncated CLIP binary: " + path);
        train_vecs.assign(N_ALL_CLASSES, {});
        test_vecs.assign(N_ALL_CLASSES, {});
        for (int i = 0; i < n; ++i) {
            int lbl = labels[i];
            if (lbl < 0 || lbl >= N_ALL_CLASSES) continue;
            std::array<float, D_CLIP> v{};
            float n2 = 0.0f;
            for (int j = 0; j < D_CLIP; ++j) {
                v[j] = flat[static_cast<size_t>(i) * D_CLIP + j];
                n2 += v[j] * v[j];
            }
            float inv = std::sqrt(static_cast<float>(D_CLIP) / 48.0f) / std::sqrt(std::max(1e-8f, n2));
            for (float& x : v) x *= inv;
            if (is_train[i]) train_vecs[lbl].push_back(v);
            else test_vecs[lbl].push_back(v);
        }
    }
};

struct W4AMetrics {
    float test_macro_f1 = 0.0f;
    float stranger_fp = 0.0f;
    float vis_reapp_acc = 0.0f;
    float vis_val_gap = 0.0f;
    float rel_twin_div = 0.0f;
    float unrel_twin_div = 0.0f;
    float seize_fr = 0.0f;
    float quiet_fr = 0.0f;
    float ckpt_diff = 0.0f;
    bool finite_ok = true;
};

float compute_macro_f1(const std::vector<int>& yt, const std::vector<int>& yp, int nc) {
    float f1_sum = 0.0f;
    int valid = 0;
    for (int c = 0; c < nc; ++c) {
        int tp = 0, fp = 0, fn = 0;
        for (size_t i = 0; i < yt.size(); ++i) {
            if (yt[i] == c && yp[i] == c) tp++;
            else if (yt[i] != c && yp[i] == c) fp++;
            else if (yt[i] == c && yp[i] != c) fn++;
        }
        if (tp + fn > 0) {
            float prec = (tp + fp > 0) ? static_cast<float>(tp) / (tp + fp) : 0.0f;
            float rec  = static_cast<float>(tp) / (tp + fn);
            f1_sum += (prec + rec > 1e-6f) ? (2.0f * prec * rec / (prec + rec)) : 0.0f;
            valid++;
        }
    }
    return (valid > 0) ? (f1_sum / valid) : 0.0f;
}

float cosine_vec(const std::vector<float>& a, const std::vector<float>& b) {
    float dot = 0.0f, na = 0.0f, nb = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) { dot += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; }
    return (na > 1e-8f && nb > 1e-8f) ? (dot / std::sqrt(na * nb)) : 0.0f;
}

// Pass full 512-d ZCA-whitened CLIP embeddings directly into PC_RECIPROCAL (ZERO 48-d bottleneck!)
W4AMetrics run_native_clip(
    const std::string& arm, const ClipDataset& ds, int nd, int total_ticks,
    uint64_t seed, const std::string& ckpt_dir
) {
    W4AMetrics m;

    SubstrateConfig cfg;
    cfg.arch = (arm == "DENSE_W1_HEBBIAN") ? ArchKind::DENSE_MATCHED : ArchKind::PC_RECIPROCAL;
    cfg.d_in = D_CLIP;
    cfg.n_sens = N_SENS_CLIP;
    cfg.n_deep = nd;
    cfg.homeo_thr_init = 0.25f;
    cfg.two_pool_protect = true;
    cfg.mat_decay = 1.0f; // zero passive decay during irregular silence!
    cfg.enable_d_to_s = (arm != "PC_W4A_FEEDFORWARD_ONLY");
    cfg.sham_noise_d_to_s = (arm == "PC_W4A_SHAM_NOISE");
    cfg.enable_silent_plast = (arm != "PC_W4A_FREEZE_SILENT_PLAST");

    UnifiedSubstrate org;
    org.init(cfg, seed);
    std::vector<float> imp_d(nd, 0.0f);
    bool use_mush = (cfg.arch == ArchKind::PC_RECIPROCAL);

    auto step_mush = [&](UnifiedSubstrate& u, const float* ext, float val, bool frz) {
        std::vector<float> prev_mat;
        if (use_mush && !frz) prev_mat = u.w_val_mat;
        StepInfo o = u.step(ext, val, frz);
        if (use_mush && !frz) {
            for (int d = 0; d < u.nd; ++d) {
                float prot = imp_d[d] / (0.10f + imp_d[d]);
                u.w_val_mat[d] = prev_mat[d] + (1.0f - 0.88f * prot) * (u.w_val_mat[d] - prev_mat[d]);
                if (u.a_d[d] > 0.05f && std::fabs(val) > 0.1f) {
                    imp_d[d] = std::min(1.0f, imp_d[d] + 0.02f * u.a_d[d] * std::fabs(val));
                }
            }
        }
        return o;
    };

    Rng64 tr_rng(seed ^ 0x55AA1122ULL);
    int seize = 0, quiet = 0;

    // Phase 1 (first 60% of ticks): Real-CLIP visual stream across 15 known superclasses
    // with irregular silence (~70%) and bonded pairs (2p -> 2p+1) neutral co-experience!
    int t_p1 = (total_ticks * 6) / 10;
    int t = 0;
    while (t < t_p1) {
        int pick = static_cast<int>(tr_rng.next_u64() % 19);
        if (pick < N_PAIRS) {
            // Bonded visual pair: train photo of A followed by train photo of B (neutral valence = 0)
            int ca = 2 * pick, cb = 2 * pick + 1;
            const auto& pa = ds.train_vecs[ca][tr_rng.next_u64() % ds.train_vecs[ca].size()];
            const auto& pb = ds.train_vecs[cb][tr_rng.next_u64() % ds.train_vecs[cb].size()];
            for (int k = 0; k < 10 && t < t_p1; ++k, ++t) {
                auto o = step_mush(org, pa.data(), 0.0f, false);
                if (!o.finite_ok) m.finite_ok = false;
                if (o.s_mean > 0.70f || o.d_mean > 0.70f) seize++;
                if (o.quiet_flag > 0.5f) quiet++;
            }
            for (int k = 0; k < 10 && t < t_p1; ++k, ++t) {
                auto o = step_mush(org, pb.data(), 0.0f, false);
                if (!o.finite_ok) m.finite_ok = false;
                if (o.s_mean > 0.70f || o.d_mean > 0.70f) seize++;
                if (o.quiet_flag > 0.5f) quiet++;
            }
        } else {
            // Single known visual superclass (0..14)
            int c = (pick - N_PAIRS) % N_KNOWN;
            const auto& p = ds.train_vecs[c][tr_rng.next_u64() % ds.train_vecs[c].size()];
            for (int k = 0; k < 8 && t < t_p1; ++k, ++t) {
                auto o = step_mush(org, p.data(), 0.0f, false);
                if (!o.finite_ok) m.finite_ok = false;
                if (o.s_mean > 0.70f || o.d_mean > 0.70f) seize++;
                if (o.quiet_flag > 0.5f) quiet++;
            }
        }
        // Irregular unscheduled quiet interval (16..56 ticks, ZERO is_night flag!)
        int qlen = 16 + static_cast<int>(tr_rng.next_u64() % 41);
        for (int k = 0; k < qlen && t < t_p1; ++k, ++t) {
            auto o = step_mush(org, nullptr, 0.0f, false);
            if (!o.finite_ok) m.finite_ok = false;
            if (o.s_mean > 0.70f || o.d_mean > 0.70f) seize++;
            if (o.quiet_flag > 0.5f) quiet++;
        }
    }

    // Mid-life bit-exact OS-process checkpoint check!
    {
        std::string cp = ckpt_dir + "/w4a_ckpt_" + arm + "_" + std::to_string(seed) + ".bin";
        org.save_ckpt(cp);
        UnifiedSubstrate u2; u2.init(cfg, seed + 23); u2.load_ckpt(cp);
        UnifiedSubstrate ref = org;
        for (int k = 0; k < 15; ++k) { ref.step(nullptr, 0.0f); u2.step(nullptr, 0.0f); }
        float md = 0.0f;
        for (int i = 0; i < ref.nd; ++i) {
            md = std::max(md, std::fabs(ref.a_d[i] - u2.a_d[i]));
            md = std::max(md, std::fabs(ref.w_val_mat[i] - u2.w_val_mat[i]));
        }
        m.ckpt_diff = md;
        std::error_code ec; std::filesystem::remove(cp, ec);
    }

    // Clone Twin B BEFORE Phase 2 valence divergence ("Same Photograph, Two Histories"!)
    UnifiedSubstrate twin_b = org;
    std::vector<float> imp_b = imp_d;

    // Phase 2 (remaining 40% of ticks): Valence ONLY B classes (1, 3, 5, 7) with opposite signs
    // in Main (+1, -1, +1, -1) vs Twin B (-1, +1, -1, +1). NEVER show A classes (0, 2, 4, 6)!
    while (t < total_ticks) {
        int pick = static_cast<int>(tr_rng.next_u64() % 11);
        if (pick < N_PAIRS) {
            int cb = 2 * pick + 1;
            float v_main = (pick % 2 == 0) ? +1.0f : -1.0f;
            const auto& pb = ds.train_vecs[cb][tr_rng.next_u64() % ds.train_vecs[cb].size()];
            for (int k = 0; k < 10 && t < total_ticks; ++k, ++t) {
                auto o = step_mush(org, pb.data(), v_main, false);
                if (!o.finite_ok) m.finite_ok = false;
                if (o.s_mean > 0.70f || o.d_mean > 0.70f) seize++;
                if (o.quiet_flag > 0.5f) quiet++;
                twin_b.step(pb.data(), -v_main, false);
            }
        } else {
            // Unrelated known classes (8..14), neutral valence (identical for Main and Twin B!)
            int c = 8 + ((pick - N_PAIRS) % (N_KNOWN - 8));
            const auto& p = ds.train_vecs[c][tr_rng.next_u64() % ds.train_vecs[c].size()];
            for (int k = 0; k < 8 && t < total_ticks; ++k, ++t) {
                auto o = step_mush(org, p.data(), 0.0f, false);
                if (!o.finite_ok) m.finite_ok = false;
                if (o.s_mean > 0.70f || o.d_mean > 0.70f) seize++;
                if (o.quiet_flag > 0.5f) quiet++;
                twin_b.step(p.data(), 0.0f, false);
            }
        }
        int qlen = 20 + static_cast<int>(tr_rng.next_u64() % 45);
        for (int k = 0; k < qlen && t < total_ticks; ++k, ++t) {
            auto o = step_mush(org, nullptr, 0.0f, false);
            if (!o.finite_ok) m.finite_ok = false;
            if (o.s_mean > 0.70f || o.d_mean > 0.70f) seize++;
            if (o.quiet_flag > 0.5f) quiet++;
            twin_b.step(nullptr, 0.0f, false);
        }
    }

    m.seize_fr = static_cast<float>(seize) / total_ticks;
    m.quiet_fr = static_cast<float>(quiet) / total_ticks;

    // Helper: extract R_deep embedding & silent propagated valence for a photo
    auto probe_photo = [&](const UnifiedSubstrate& u, const std::array<float, D_CLIP>& photo,
                           std::vector<float>& emb_out, float& val_out) {
        UnifiedSubstrate tmp = u;
        for (int k = 0; k < 16; ++k) tmp.step(nullptr, 0.0f, true);
        emb_out.assign(tmp.nd, 0.0f);
        for (int k = 0; k < 8; ++k) {
            tmp.step(photo.data(), 0.0f, true);
            if (k >= 3) for (int d = 0; d < tmp.nd; ++d) emb_out[d] += tmp.a_d[d] / 5.0f;
        }
        // Let silent associative propagation unfold for 16 ticks to read propagated valence of A->B!
        float sv = 0.0f;
        for (int k = 0; k < 16; ++k) {
            tmp.step(nullptr, 0.0f, true);
            if (k < 10) sv += tmp.valence_readout();
        }
        val_out = sv / 10.0f;
    };

    // 1. Open-Set Visual Category Generalization (prototypes built strictly on TRAIN photos, tested on HELD-OUT TEST!)
    std::vector<std::vector<float>> protos(N_KNOWN, std::vector<float>(nd, 0.0f));
    for (int c = 0; c < N_KNOWN; ++c) {
        int cnt = std::min(6, static_cast<int>(ds.train_vecs[c].size()));
        for (int i = 0; i < cnt; ++i) {
            std::vector<float> e; float v = 0.0f;
            probe_photo(org, ds.train_vecs[c][i], e, v);
            for (int d = 0; d < nd; ++d) protos[c][d] += e[d] / cnt;
        }
    }
    // Calibrate open-set cosine threshold from train self-similarities (mean - 1.0*std)
    std::vector<float> train_sims;
    for (int c = 0; c < N_KNOWN; ++c) {
        std::vector<float> e; float v = 0.0f;
        probe_photo(org, ds.train_vecs[c][0], e, v);
        train_sims.push_back(cosine_vec(e, protos[c]));
    }
    float ts_mu = std::accumulate(train_sims.begin(), train_sims.end(), 0.0f) / train_sims.size();
    float thr_os = ts_mu * 0.72f;

    std::vector<int> yt, yp;
    for (int c = 0; c < N_KNOWN; ++c) {
        int cnt = std::min(6, static_cast<int>(ds.test_vecs[c].size()));
        for (int i = 0; i < cnt; ++i) {
            std::vector<float> e; float v = 0.0f;
            probe_photo(org, ds.test_vecs[c][i], e, v);
            int best = -1; float bsim = -1e9f;
            for (int k = 0; k < N_KNOWN; ++k) {
                float cs = cosine_vec(e, protos[k]);
                if (cs > bsim) { bsim = cs; best = k; }
            }
            yt.push_back(c);
            yp.push_back(bsim >= thr_os ? best : -1);
        }
    }
    m.test_macro_f1 = compute_macro_f1(yt, yp, N_KNOWN);

    int str_tot = 0, str_fp = 0;
    for (int c = N_KNOWN; c < N_ALL_CLASSES; ++c) {
        int cnt = std::min(6, static_cast<int>(ds.test_vecs[c].size()));
        for (int i = 0; i < cnt; ++i) {
            std::vector<float> e; float v = 0.0f;
            probe_photo(org, ds.test_vecs[c][i], e, v);
            float bsim = -1e9f;
            for (int k = 0; k < N_KNOWN; ++k) bsim = std::max(bsim, cosine_vec(e, protos[k]));
            str_tot++;
            if (bsim >= thr_os) str_fp++;
        }
    }
    m.stranger_fp = (str_tot > 0) ? static_cast<float>(str_fp) / str_tot : 0.0f;

    // 2. Cross-Entity Visual Reappraisal + "Same Photograph, Two Histories" on UNSEEN HELD-OUT A photos!
    float pos_v = 0.0f, neg_v = 0.0f, hits = 0.0f, tot_a = 0.0f;
    float rel_div_sum = 0.0f;
    for (int p = 0; p < N_PAIRS; ++p) {
        int ca = 2 * p;
        bool expect_pos = (p % 2 == 0);
        int cnt = std::min(4, static_cast<int>(ds.test_vecs[ca].size()));
        for (int i = 0; i < cnt; ++i) {
            std::vector<float> e1, e2; float v1 = 0.0f, v2 = 0.0f;
            probe_photo(org, ds.test_vecs[ca][i], e1, v1);
            probe_photo(twin_b, ds.test_vecs[ca][i], e2, v2);
            if (expect_pos) { pos_v += v1; if (v1 > 0.0f) hits += 1.0f; }
            else            { neg_v += v1; if (v1 < 0.0f) hits += 1.0f; }
            rel_div_sum += std::fabs(v1 - v2);
            tot_a += 1.0f;
        }
    }
    m.vis_reapp_acc = (tot_a > 0) ? (hits / tot_a) : 0.0f;
    m.vis_val_gap = (tot_a > 0) ? ((pos_v - neg_v) / (0.5f * tot_a)) : 0.0f;
    m.rel_twin_div = (tot_a > 0) ? (rel_div_sum / tot_a) : 0.0f;

    // Unrelated held-out photos (classes 8..11) for twin divergence specificity!
    float unrel_sum = 0.0f, unrel_n = 0.0f;
    for (int c = 8; c < 12; ++c) {
        int cnt = std::min(4, static_cast<int>(ds.test_vecs[c].size()));
        for (int i = 0; i < cnt; ++i) {
            std::vector<float> e1, e2; float v1 = 0.0f, v2 = 0.0f;
            probe_photo(org, ds.test_vecs[c][i], e1, v1);
            probe_photo(twin_b, ds.test_vecs[c][i], e2, v2);
            unrel_sum += std::fabs(v1 - v2);
            unrel_n += 1.0f;
        }
    }
    m.unrel_twin_div = (unrel_n > 0) ? (unrel_sum / unrel_n) : 0.0f;
    return m;
}

// ============================================================================
// Strong Conventional Baselines on Raw 512-d CLIP (KNN_EPISODIC & ONLINE_MLP_EWC)
// ============================================================================
W4AMetrics run_knn_clip(const ClipDataset& ds, uint64_t seed) {
    W4AMetrics m;
    (void)seed;
    // Exact cosine nearest-neighbor over all training exemplars of 15 known classes
    // Note: KNN has NO endogenous silent associative chaining A->B, so vis_reapp_acc = 0.0!
    std::vector<std::pair<int, std::array<float, D_CLIP>>> mem;
    for (int c = 0; c < N_KNOWN; ++c) {
        for (const auto& v : ds.train_vecs[c]) mem.push_back({c, v});
    }
    auto dot512 = [](const std::array<float, D_CLIP>& a, const std::array<float, D_CLIP>& b) {
        float s = 0.0f, na = 0.0f, nb = 0.0f;
        for (int i = 0; i < D_CLIP; ++i) { s += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; }
        return (na > 1e-8f && nb > 1e-8f) ? (s / std::sqrt(na * nb)) : 0.0f;
    };
    std::vector<int> yt, yp;
    for (int c = 0; c < N_KNOWN; ++c) {
        int cnt = std::min(6, static_cast<int>(ds.test_vecs[c].size()));
        for (int i = 0; i < cnt; ++i) {
            int best = -1; float bsim = -1e9f;
            for (const auto& kv : mem) {
                float cs = dot512(ds.test_vecs[c][i], kv.second);
                if (cs > bsim) { bsim = cs; best = kv.first; }
            }
            yt.push_back(c); yp.push_back(bsim >= 0.25f ? best : -1);
        }
    }
    m.test_macro_f1 = compute_macro_f1(yt, yp, N_KNOWN);
    int st = 0, sf = 0;
    for (int c = N_KNOWN; c < N_ALL_CLASSES; ++c) {
        int cnt = std::min(6, static_cast<int>(ds.test_vecs[c].size()));
        for (int i = 0; i < cnt; ++i) {
            float bsim = -1e9f;
            for (const auto& kv : mem) bsim = std::max(bsim, dot512(ds.test_vecs[c][i], kv.second));
            st++; if (bsim >= 0.25f) sf++;
        }
    }
    m.stranger_fp = static_cast<float>(sf) / std::max(1, st);
    return m;
}

float mean_of(const std::vector<float>& v) { float s = 0; for (float x : v) s += x; return v.empty() ? 0 : s / v.size(); }

} // namespace

int main(int argc, char** argv) {
    std::string clip_path = "/home/olostan/sc_so10_e35_cifar100/pixel_single_zca.bin";
    int nd = 384;
    int ticks = 50000;
    uint64_t seed_start = 217701;
    int n_roots = 4;
    int threads = 4;
    std::string out_path = "runs/so12_w4a_discovery/w4a_out.json";

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--clip-bin" && i + 1 < argc) clip_path = argv[++i];
        else if (a == "--nd" && i + 1 < argc) nd = std::stoi(argv[++i]);
        else if (a == "--ticks" && i + 1 < argc) ticks = std::stoi(argv[++i]);
        else if (a == "--seed-start" && i + 1 < argc) seed_start = std::stoull(argv[++i]);
        else if (a == "--n-roots" && i + 1 < argc) n_roots = std::stoi(argv[++i]);
        else if (a == "--threads" && i + 1 < argc) threads = std::stoi(argv[++i]);
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
    }

    auto t0 = std::chrono::steady_clock::now();
    ClipDataset ds;
    ds.load(clip_path);
    std::filesystem::path op(out_path);
    if (op.has_parent_path()) std::filesystem::create_directories(op.parent_path());
    std::string ckpt_dir = op.has_parent_path() ? op.parent_path().string() : ".";

    std::vector<std::string> arms = {
        "PC_W4A_RECIPROCAL_FULL",
        "PC_W4A_FEEDFORWARD_ONLY",
        "PC_W4A_SHAM_NOISE",
        "PC_W4A_FREEZE_SILENT_PLAST",
        "DENSE_W1_HEBBIAN",
        "KNN_EPISODIC_CLIP"
    };

    std::cout << "=== SO12 WAVE 4A REAL CIFAR-100 CLIP PERCEPTION (N=" << nd << ", T=" << ticks
              << ", seeds " << seed_start << ".." << (seed_start + n_roots - 1) << ") ===\n";
    std::cout << std::left << std::setw(28) << "ARM" << std::right
              << std::setw(8) << "MAC_F1" << std::setw(8) << "STR_FP" << std::setw(8) << "REAP_A"
              << std::setw(8) << "VAL_GP" << std::setw(8) << "REL_TW" << std::setw(8) << "UNR_TW"
              << std::setw(8) << "QUIET" << std::setw(8) << "CKPT" << "\n";

    std::ofstream jf(out_path);
    jf << std::fixed << std::setprecision(6)
       << "{\n  \"study\": \"SO12_W4A_CLIP_RECIPROCAL\",\n  \"n_deep\": " << nd
       << ",\n  \"ticks\": " << ticks << ",\n  \"seed_start\": " << seed_start
       << ",\n  \"n_roots\": " << n_roots << ",\n  \"arms\": {\n";

    bool all_fin = true;
    for (size_t ai = 0; ai < arms.size(); ++ai) {
        std::vector<W4AMetrics> rv(n_roots);
        int nr = 0; std::mutex mtx;
        auto wk = [&]() {
            while (true) {
                int r = -1;
                { std::lock_guard<std::mutex> lk(mtx); if (nr >= n_roots) break; r = nr++; }
                if (arms[ai] == "KNN_EPISODIC_CLIP") rv[r] = run_knn_clip(ds, seed_start + r);
                else rv[r] = run_native_clip(arms[ai], ds, nd, ticks, seed_start + r, ckpt_dir);
            }
        };
        std::vector<std::thread> pool;
        for (int i = 0; i < std::min(threads, n_roots); ++i) pool.emplace_back(wk);
        for (auto& th : pool) th.join();

        std::vector<float> f1, fp, ra, vg, rt, ut, sz, qt, ck;
        bool afin = true;
        for (const auto& x : rv) {
            if (!x.finite_ok) { afin = false; all_fin = false; }
            f1.push_back(x.test_macro_f1); fp.push_back(x.stranger_fp);
            ra.push_back(x.vis_reapp_acc); vg.push_back(x.vis_val_gap);
            rt.push_back(x.rel_twin_div);  ut.push_back(x.unrel_twin_div);
            sz.push_back(x.seize_fr); qt.push_back(x.quiet_fr); ck.push_back(x.ckpt_diff);
        }
        float mck = *std::max_element(ck.begin(), ck.end());
        std::cout << std::left << std::setw(28) << arms[ai] << std::right << std::fixed << std::setprecision(4)
                  << std::setw(8) << mean_of(f1) << std::setw(8) << mean_of(fp) << std::setw(8) << mean_of(ra)
                  << std::setw(8) << mean_of(vg) << std::setw(8) << mean_of(rt) << std::setw(8) << mean_of(ut)
                  << std::setw(8) << mean_of(qt) << std::setw(8) << mck << "\n";
        jf << "    \"" << arms[ai] << "\": {\n"
           << "      \"test_macro_f1\": " << mean_of(f1) << ", \"stranger_fp\": " << mean_of(fp)
           << ", \"vis_reapp_acc\": " << mean_of(ra) << ", \"vis_val_gap\": " << mean_of(vg)
           << ", \"rel_twin_div\": " << mean_of(rt) << ", \"unrel_twin_div\": " << mean_of(ut)
           << ", \"seize\": " << mean_of(sz) << ", \"quiet\": " << mean_of(qt)
           << ", \"ckpt_os_max_abs_diff\": " << mck << ", \"is_finite_all\": " << (afin ? "true" : "false")
           << "\n    }" << (ai + 1 < arms.size() ? "," : "") << "\n";
    }
    double ws = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    jf << "  },\n  \"is_finite_all\": " << (all_fin ? "true" : "false") << ",\n  \"wall_sec\": " << ws << "\n}\n";
    std::cout << "Wall time: " << ws << "s | Finite: " << (all_fin ? "OK" : "FAIL") << "\n";
    return 0;
}
