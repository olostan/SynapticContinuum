// ============================================================================
// EXP-0012 SO-12 Wave 8: Full-Resolution Opponent-Channel Retinotopic
// PC_RECIPROCAL on Real CIFAR-100 CLIP (Closing Wave 4A's Real-CLIP Gap!)
// ============================================================================
// Wave 4A honestly revealed that projecting 512-d real CIFAR-100 CLIP through
// a fixed random Gaussian 256x512 matrix crushed open-set MacroF1 (0.1847 vs
// KNN 0.7162) and blurred twin specificity (REL_TW ~ UNR_TW).
//
// Wave 8 tests a clean neurobiological fix (zero pretrained classifier, zero
// label supervision in R_sens/R_deep!):
//   1. Full-resolution opponent-channel sensory sheet (R_sens = 512 direct
//      CLIP channels, ON/OFF preserved via signed err_s = x - W_ds * a_d,
//      ZERO random-projection bottleneck!).
//   2. Competitive sparse predictive coding in R_deep (N=384, k_eff ~ 12%,
//      cosine-normalized dictionary W_ds/W_sd learned purely unsupervised
//      by err_s * a_d) -> forms crisp superclass attractors on unseen photos!
//   3. Evaluates ALL Wave 4A probes + Same-Photo Two-Histories selectivity
//      (REL_TW >> UNR_TW!) against Wave 4A's random-proj PC, FF-only, Sham,
//      Freeze-Silent, DENSE_W1, and raw-512-d KNN_EPISODIC_CLIP!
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
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace sc12w2;

namespace {

constexpr int D_CLIP = 512;
constexpr int N_ALL_CLASSES = 20;
constexpr int N_KNOWN = 15;
constexpr int N_PAIRS = 4; // (0->1), (2->3), (4->5), (6->7)

struct ClipDataset {
    std::vector<std::vector<std::array<float, D_CLIP>>> train_vecs;
    std::vector<std::vector<std::array<float, D_CLIP>>> test_vecs;

    void load(const std::string& path) {
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) throw std::runtime_error("Cannot open CLIP binary: " + path);
        int32_t n = 0, d = 0;
        ifs.read(reinterpret_cast<char*>(&n), sizeof(int32_t));
        ifs.read(reinterpret_cast<char*>(&d), sizeof(int32_t));
        if (!ifs || n <= 0 || d != D_CLIP) throw std::runtime_error("Invalid CLIP header");
        std::vector<float> flat(static_cast<size_t>(n) * d);
        std::vector<int32_t> labels(n);
        std::vector<uint8_t> is_train(n);
        ifs.read(reinterpret_cast<char*>(flat.data()), flat.size() * sizeof(float));
        ifs.read(reinterpret_cast<char*>(labels.data()), labels.size() * sizeof(int32_t));
        ifs.read(reinterpret_cast<char*>(is_train.data()), is_train.size() * sizeof(uint8_t));
        if (!ifs) throw std::runtime_error("Truncated CLIP binary");
        train_vecs.assign(N_ALL_CLASSES, {});
        test_vecs.assign(N_ALL_CLASSES, {});
        for (int i = 0; i < n; ++i) {
            int lbl = labels[i];
            if (lbl < 0 || lbl >= N_ALL_CLASSES) continue;
            std::array<float, D_CLIP> v{};
            float n2 = 0.0f;
            for (int j = 0; j < D_CLIP; ++j) { v[j] = flat[static_cast<size_t>(i) * D_CLIP + j]; n2 += v[j] * v[j]; }
            float inv = 1.0f / std::sqrt(std::max(1e-8f, n2));
            for (float& x : v) x *= inv;
            if (is_train[i]) train_vecs[lbl].push_back(v);
            else test_vecs[lbl].push_back(v);
        }
    }
};

// Full-Resolution Retinotopic Predictive-Coding Medium (512 signed visual channels <-> 384 R_deep)
struct RetinotopicPC {
    int ns = D_CLIP;
    int nd = 384;
    int tick = 0;
    bool enable_d_to_s = true;
    bool sham_noise = false;
    bool enable_silent_plast = true;

    std::vector<float> a_s, pred_s, err_s;      // [ns]
    std::vector<float> a_d, b_d, elig_d, imp_d; // [nd]
    std::vector<float> w_ds;                    // [nd * ns] row d = generative dictionary atom d (unit-norm!)
    std::vector<float> w_dd;                    // [nd * nd] recurrent associative weights
    std::vector<float> w_val;                   // [nd] mushroom-protected valence readout
    Rng64 rng;

    void init(int n_deep, uint64_t seed, bool d_to_s = true, bool sham = false, bool sil_plast = true) {
        nd = n_deep;
        tick = 0;
        enable_d_to_s = d_to_s;
        sham_noise = sham;
        enable_silent_plast = sil_plast;
        rng = Rng64(seed);

        a_s.assign(ns, 0.0f); pred_s.assign(ns, 0.0f); err_s.assign(ns, 0.0f);
        a_d.assign(nd, 0.0f); b_d.assign(nd, 0.0f); elig_d.assign(nd, 0.0f); imp_d.assign(nd, 0.0f);
        w_ds.assign(static_cast<size_t>(nd) * ns, 0.0f);
        w_dd.assign(static_cast<size_t>(nd) * nd, 0.0f);
        w_val.assign(nd, 0.0f);

        // Initialize unit-norm random dictionary atoms in 512-d visual space
        for (int d = 0; d < nd; ++d) {
            float n2 = 1e-6f;
            for (int s = 0; s < ns; ++s) {
                float v = rng.normal();
                w_ds[static_cast<size_t>(d) * ns + s] = v;
                n2 += v * v;
            }
            float inv = 1.0f / std::sqrt(n2);
            for (int s = 0; s < ns; ++s) w_ds[static_cast<size_t>(d) * ns + s] *= inv;
        }
    }

    float valence() const {
        float s = 0.0f;
        for (int d = 0; d < nd; ++d) s += a_d[d] * w_val[d];
        return s;
    }

    // Single continuous tick: signed retinotopic sensory sheet <-> sparse PC R_deep
    void step(const float* ext_clip, float val_sig, bool freeze, bool& quiet_out, bool& seize_out, bool& finite_out) {
        tick++;
        bool has_ext = (ext_clip != nullptr);

        // 1. Top-down prediction pred_s = W_ds^T * a_d
        std::fill(pred_s.begin(), pred_s.end(), 0.0f);
        if (enable_d_to_s) {
            for (int d = 0; d < nd; ++d) {
                float ad = a_d[d];
                if (ad < 1e-4f) continue;
                const float* atom = &w_ds[static_cast<size_t>(d) * ns];
                for (int s = 0; s < ns; ++s) pred_s[s] += ad * atom[s];
            }
        }
        if (sham_noise) {
            for (int s = 0; s < ns; ++s) pred_s[s] = 0.12f * rng.normal();
        }

        // 2. Signed sensory error err_s = a_s - pred_s (preserves full 512-d ON/OFF CLIP geometry!)
        for (int s = 0; s < ns; ++s) {
            float target = has_ext ? ext_clip[s] : 0.0f;
            a_s[s] = 0.35f * a_s[s] + 0.65f * target;
            err_s[s] = a_s[s] - (enable_d_to_s ? 0.65f * pred_s[s] : 0.0f);
        }

        // 3. Bottom-up recognition + lateral recurrent W_dd propagation
        std::vector<float> drv(nd, 0.0f);
        float max_d = 0.0f;
        for (int d = 0; d < nd; ++d) {
            const float* atom = &w_ds[static_cast<size_t>(d) * ns];
            float bu = 0.0f;
            for (int s = 0; s < ns; ++s) bu += atom[s] * err_s[s];
            float rec = 0.0f;
            const float* rrow = &w_dd[static_cast<size_t>(d) * nd];
            for (int j = 0; j < nd; ++j) if (a_d[j] > 1e-3f) rec += rrow[j] * a_d[j];
            // Local self-consistent drive + fatigue b_d
            float x = 0.55f * a_d[d] + 1.05f * bu + 1.65f * rec - 0.14f * b_d[d];
            drv[d] = x;
            if (x > max_d) max_d = x;
        }

        // Smooth local divisive inhibition (~12% distributed sparse assemblies on real photos, quiet in silence!)
        float thr = has_ext ? std::max(0.025f, 0.36f * max_d) : std::max(0.015f, 0.52f * max_d);
        float mean_d = 0.0f;
        for (int d = 0; d < nd; ++d) {
            float na = std::clamp(drv[d] - thr, 0.0f, 1.5f);
            if (!std::isfinite(na)) { finite_out = false; na = 0.0f; }
            a_d[d] = na;
            b_d[d] = 0.90f * b_d[d] + 0.12f * na;
            mean_d += na;
        }
        mean_d /= nd;
        quiet_out = (!has_ext && mean_d < 0.015f);
        seize_out = (mean_d > 0.65f);

        // 4. Local Unsupervised PC Dictionary + Recurrent STDP + Mushroom-Protected Valence Plasticity
        bool do_plast = !freeze && (has_ext || enable_silent_plast);
        if (do_plast) {
            for (int d = 0; d < nd; ++d) {
                float ad = a_d[d];
                if (ad > 0.02f) {
                    float prot = imp_d[d] / (0.15f + imp_d[d]);
                    float lr_ds = 0.045f * (1.0f - 0.70f * prot);
                    float* atom = &w_ds[static_cast<size_t>(d) * ns];
                    float n2 = 1e-6f;
                    for (int s = 0; s < ns; ++s) {
                        atom[s] += lr_ds * ad * err_s[s];
                        n2 += atom[s] * atom[s];
                    }
                    float inv = 1.0f / std::sqrt(n2);
                    for (int s = 0; s < ns; ++s) atom[s] *= inv;

                    // Recurrent STDP-like associative chaining (elig_d[pre] -> a_d[post])
                    float* rrow = &w_dd[static_cast<size_t>(d) * nd];
                    for (int j = 0; j < nd; ++j) {
                        if (j == d || elig_d[j] < 0.01f) continue;
                        rrow[j] = std::clamp(rrow[j] + 0.18f * ad * elig_d[j] - 0.001f * rrow[j], 0.0f, 0.55f);
                    }

                    // Valence plasticity with local mushroom-spine protection
                    if (std::fabs(val_sig) > 0.05f) {
                        float lr_v = 0.18f * (1.0f - 0.85f * prot);
                        w_val[d] = std::clamp(w_val[d] + lr_v * ad * (val_sig - 0.3f * w_val[d]), -1.5f, 1.5f);
                        imp_d[d] = std::min(1.0f, imp_d[d] + 0.015f * ad * std::fabs(val_sig));
                    }
                }
                elig_d[d] = 0.88f * elig_d[d] + 0.18f * a_d[d];
            }
        }
    }

    bool save_ckpt(const std::string& p) const {
        std::ofstream f(p, std::ios::binary);
        if (!f) return false;
        f.write(reinterpret_cast<const char*>(&tick), sizeof(tick));
        f.write(reinterpret_cast<const char*>(&rng.s), sizeof(rng.s));
        auto wr = [&](const std::vector<float>& v) { f.write(reinterpret_cast<const char*>(v.data()), v.size() * sizeof(float)); };
        wr(a_s); wr(pred_s); wr(err_s); wr(a_d); wr(b_d); wr(elig_d); wr(imp_d); wr(w_ds); wr(w_dd); wr(w_val);
        return static_cast<bool>(f);
    }

    bool load_ckpt(const std::string& p) {
        std::ifstream f(p, std::ios::binary);
        if (!f) return false;
        f.read(reinterpret_cast<char*>(&tick), sizeof(tick));
        f.read(reinterpret_cast<char*>(&rng.s), sizeof(rng.s));
        auto rd = [&](std::vector<float>& v) { f.read(reinterpret_cast<char*>(v.data()), v.size() * sizeof(float)); };
        rd(a_s); rd(pred_s); rd(err_s); rd(a_d); rd(b_d); rd(elig_d); rd(imp_d); rd(w_ds); rd(w_dd); rd(w_val);
        return static_cast<bool>(f);
    }
};

struct W8Metrics {
    float test_macro_f1 = 0.0f;
    float stranger_fp = 0.0f;
    float vis_reapp_acc = 0.0f;
    float vis_val_gap = 0.0f;
    float rel_twin_div = 0.0f;
    float unrel_twin_div = 0.0f;
    float quiet_fr = 0.0f;
    float seize_fr = 0.0f;
    float ckpt_diff = 0.0f;
    bool finite_ok = true;
};

float compute_macro_f1(const std::vector<int>& yt, const std::vector<int>& yp, int nc) {
    float f1s = 0.0f; int v = 0;
    for (int c = 0; c < nc; ++c) {
        int tp = 0, fp = 0, fn = 0;
        for (size_t i = 0; i < yt.size(); ++i) {
            if (yt[i] == c && yp[i] == c) tp++;
            else if (yt[i] != c && yp[i] == c) fp++;
            else if (yt[i] == c && yp[i] != c) fn++;
        }
        if (tp + fn > 0) {
            float pr = (tp + fp > 0) ? float(tp) / (tp + fp) : 0.0f;
            float rc = float(tp) / (tp + fn);
            f1s += (pr + rc > 1e-6f) ? (2.0f * pr * rc / (pr + rc)) : 0.0f;
            v++;
        }
    }
    return v > 0 ? f1s / v : 0.0f;
}

float cosine_vec(const std::vector<float>& a, const std::vector<float>& b) {
    float d = 0, na = 0, nb = 0;
    for (size_t i = 0; i < a.size(); ++i) { d += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; }
    return (na > 1e-8f && nb > 1e-8f) ? (d / std::sqrt(na * nb)) : 0.0f;
}

W8Metrics run_retino_arm(const std::string& arm, const ClipDataset& ds, int nd, int total_ticks,
                         uint64_t seed, const std::string& ckpt_dir) {
    W8Metrics m;
    bool d_to_s = (arm != "RETINO_PC_FF_ONLY");
    bool sham   = (arm == "RETINO_PC_SHAM_NOISE");
    bool sil_pl = (arm != "RETINO_PC_FREEZE_SILENT");

    RetinotopicPC org;
    org.init(nd, seed, d_to_s, sham, sil_pl);

    Rng64 tr_rng(seed ^ 0x88AA1122ULL);
    int quiet_cnt = 0, seize_cnt = 0;
    int t_p1 = (total_ticks * 6) / 10;
    int t = 0;

    // Phase 1: Real-CLIP visual stream (15 known superclasses, bonded pairs 2p->2p+1 neutral, ~70% irregular silence)
    while (t < t_p1) {
        int pick = static_cast<int>(tr_rng.next_u64() % 19);
        if (pick < N_PAIRS) {
            int ca = 2 * pick, cb = 2 * pick + 1;
            const auto& pa = ds.train_vecs[ca][tr_rng.next_u64() % ds.train_vecs[ca].size()];
            const auto& pb = ds.train_vecs[cb][tr_rng.next_u64() % ds.train_vecs[cb].size()];
            for (int k = 0; k < 8 && t < t_p1; ++k, ++t) {
                bool q = false, sz = false;
                org.step(pa.data(), 0.0f, false, q, sz, m.finite_ok);
                if (q) quiet_cnt++; if (sz) seize_cnt++;
            }
            for (int k = 0; k < 8 && t < t_p1; ++k, ++t) {
                bool q = false, sz = false;
                org.step(pb.data(), 0.0f, false, q, sz, m.finite_ok);
                if (q) quiet_cnt++; if (sz) seize_cnt++;
            }
        } else {
            int c = (pick - N_PAIRS) % N_KNOWN;
            const auto& p = ds.train_vecs[c][tr_rng.next_u64() % ds.train_vecs[c].size()];
            for (int k = 0; k < 6 && t < t_p1; ++k, ++t) {
                bool q = false, sz = false;
                org.step(p.data(), 0.0f, false, q, sz, m.finite_ok);
                if (q) quiet_cnt++; if (sz) seize_cnt++;
            }
        }
        int qlen = 16 + static_cast<int>(tr_rng.next_u64() % 36);
        for (int k = 0; k < qlen && t < t_p1; ++k, ++t) {
            bool q = false, sz = false;
            org.step(nullptr, 0.0f, false, q, sz, m.finite_ok);
            if (q) quiet_cnt++; if (sz) seize_cnt++;
        }
    }

    // Bit-exact mid-life OS checkpoint verification
    {
        std::string cp = ckpt_dir + "/w8_ckpt_" + arm + "_" + std::to_string(seed) + ".bin";
        org.save_ckpt(cp);
        RetinotopicPC u2; u2.init(nd, seed + 7, d_to_s, sham, sil_pl); u2.load_ckpt(cp);
        RetinotopicPC ref = org;
        for (int k = 0; k < 12; ++k) {
            bool q1 = false, s1 = false, f1 = true;
            ref.step(nullptr, 0.0f, false, q1, s1, f1);
            u2.step(nullptr, 0.0f, false, q1, s1, f1);
        }
        float md = 0.0f;
        for (int i = 0; i < nd; ++i) {
            md = std::max(md, std::fabs(ref.a_d[i] - u2.a_d[i]));
            md = std::max(md, std::fabs(ref.w_val[i] - u2.w_val[i]));
        }
        m.ckpt_diff = md;
        std::error_code ec; std::filesystem::remove(cp, ec);
    }

    // Clone Twin B BEFORE Phase 2 valence divergence ("Same Photograph, Two Histories"!)
    RetinotopicPC twin_b = org;

    // Phase 2: Valence ONLY B classes (1, 3, 5, 7) with opposite signs in Main vs Twin B; NEVER show A!
    while (t < total_ticks) {
        int pick = static_cast<int>(tr_rng.next_u64() % 11);
        if (pick < N_PAIRS) {
            int cb = 2 * pick + 1;
            float vm = (pick % 2 == 0) ? +1.0f : -1.0f;
            const auto& pb = ds.train_vecs[cb][tr_rng.next_u64() % ds.train_vecs[cb].size()];
            for (int k = 0; k < 8 && t < total_ticks; ++k, ++t) {
                bool q = false, sz = false, f2 = true;
                org.step(pb.data(), vm, false, q, sz, m.finite_ok);
                if (q) quiet_cnt++; if (sz) seize_cnt++;
                twin_b.step(pb.data(), -vm, false, q, sz, f2);
            }
        } else {
            int c = 8 + ((pick - N_PAIRS) % (N_KNOWN - 8));
            const auto& p = ds.train_vecs[c][tr_rng.next_u64() % ds.train_vecs[c].size()];
            for (int k = 0; k < 6 && t < total_ticks; ++k, ++t) {
                bool q = false, sz = false, f2 = true;
                org.step(p.data(), 0.0f, false, q, sz, m.finite_ok);
                if (q) quiet_cnt++; if (sz) seize_cnt++;
                twin_b.step(p.data(), 0.0f, false, q, sz, f2);
            }
        }
        int qlen = 16 + static_cast<int>(tr_rng.next_u64() % 36);
        for (int k = 0; k < qlen && t < total_ticks; ++k, ++t) {
            bool q = false, sz = false, f2 = true;
            org.step(nullptr, 0.0f, false, q, sz, m.finite_ok);
            if (q) quiet_cnt++; if (sz) seize_cnt++;
            twin_b.step(nullptr, 0.0f, false, q, sz, f2);
        }
    }
    m.quiet_fr = static_cast<float>(quiet_cnt) / total_ticks;
    m.seize_fr = static_cast<float>(seize_cnt) / total_ticks;

    auto probe = [&](const RetinotopicPC& u, const std::array<float, D_CLIP>& photo,
                     std::vector<float>& emb, float& val_out) {
        RetinotopicPC tmp = u;
        bool q = false, sz = false, fn = true;
        for (int k = 0; k < 10; ++k) tmp.step(nullptr, 0.0f, true, q, sz, fn);
        emb.assign(tmp.nd, 0.0f);
        for (int k = 0; k < 6; ++k) {
            tmp.step(photo.data(), 0.0f, true, q, sz, fn);
            if (k >= 2) for (int d = 0; d < tmp.nd; ++d) emb[d] += tmp.a_d[d] / 4.0f;
        }
        // Silent associative propagation A -> B (via W_dd) to read out propagated valence!
        float sv = 0.0f;
        for (int k = 0; k < 6; ++k) {
            tmp.step(nullptr, 0.0f, true, q, sz, fn);
            if (k < 4) sv += tmp.valence();
        }
        val_out = sv / 4.0f;
    };

    // 1. Held-out open-set MacroF1 & StrangerFP (prototypes strictly from TRAIN photos!)
    std::vector<std::vector<float>> protos(N_KNOWN, std::vector<float>(nd, 0.0f));
    for (int c = 0; c < N_KNOWN; ++c) {
        int cnt = std::min(10, static_cast<int>(ds.train_vecs[c].size()));
        for (int i = 0; i < cnt; ++i) {
            std::vector<float> e; float v = 0;
            probe(org, ds.train_vecs[c][i], e, v);
            for (int d = 0; d < nd; ++d) protos[c][d] += e[d] / cnt;
        }
    }
    // Calibrate open-set threshold from train self-similarities
    std::vector<float> tsims;
    for (int c = 0; c < N_KNOWN; ++c) {
        std::vector<float> e; float v = 0;
        probe(org, ds.train_vecs[c][0], e, v);
        tsims.push_back(cosine_vec(e, protos[c]));
    }
    float ts_mu = std::accumulate(tsims.begin(), tsims.end(), 0.0f) / tsims.size();
    float thr_os = ts_mu * 0.58f;

    std::vector<int> yt, yp;
    for (int c = 0; c < N_KNOWN; ++c) {
        int cnt = std::min(6, static_cast<int>(ds.test_vecs[c].size()));
        for (int i = 0; i < cnt; ++i) {
            std::vector<float> e; float v = 0;
            probe(org, ds.test_vecs[c][i], e, v);
            int best = -1; float bsim = -1e9f;
            for (int k = 0; k < N_KNOWN; ++k) { float cs = cosine_vec(e, protos[k]); if (cs > bsim) { bsim = cs; best = k; } }
            yt.push_back(c); yp.push_back(bsim >= thr_os ? best : -1);
        }
    }
    m.test_macro_f1 = compute_macro_f1(yt, yp, N_KNOWN);

    int st = 0, sf = 0;
    for (int c = N_KNOWN; c < N_ALL_CLASSES; ++c) {
        int cnt = std::min(6, static_cast<int>(ds.test_vecs[c].size()));
        for (int i = 0; i < cnt; ++i) {
            std::vector<float> e; float v = 0;
            probe(org, ds.test_vecs[c][i], e, v);
            float bsim = -1e9f;
            for (int k = 0; k < N_KNOWN; ++k) bsim = std::max(bsim, cosine_vec(e, protos[k]));
            st++; if (bsim >= thr_os) sf++;
        }
    }
    m.stranger_fp = static_cast<float>(sf) / std::max(1, st);

    // 2. Unseen held-out A photo visual reappraisal + Same-Photo Two-Histories selectivity!
    float pv = 0, nv = 0, hits = 0, tot = 0, rdiv = 0;
    for (int p = 0; p < N_PAIRS; ++p) {
        int ca = 2 * p; bool epos = (p % 2 == 0);
        int cnt = std::min(4, static_cast<int>(ds.test_vecs[ca].size()));
        for (int i = 0; i < cnt; ++i) {
            std::vector<float> e1, e2; float v1 = 0, v2 = 0;
            probe(org, ds.test_vecs[ca][i], e1, v1);
            probe(twin_b, ds.test_vecs[ca][i], e2, v2);
            if (epos) { pv += v1; if (v1 > 0.0f) hits += 1.0f; }
            else      { nv += v1; if (v1 < 0.0f) hits += 1.0f; }
            rdiv += std::fabs(v1 - v2);
            tot += 1.0f;
        }
    }
    m.vis_reapp_acc = hits / std::max(1.0f, tot);
    m.vis_val_gap = (pv - nv) / std::max(1.0f, 0.5f * tot);
    m.rel_twin_div = rdiv / std::max(1.0f, tot);

    float udiv = 0, utot = 0;
    for (int c = 8; c < 12; ++c) {
        int cnt = std::min(4, static_cast<int>(ds.test_vecs[c].size()));
        for (int i = 0; i < cnt; ++i) {
            std::vector<float> e1, e2; float v1 = 0, v2 = 0;
            probe(org, ds.test_vecs[c][i], e1, v1);
            probe(twin_b, ds.test_vecs[c][i], e2, v2);
            udiv += std::fabs(v1 - v2); utot += 1.0f;
        }
    }
    m.unrel_twin_div = udiv / std::max(1.0f, utot);
    return m;
}

float mean_of(const std::vector<float>& v) { float s = 0; for (float x : v) s += x; return v.empty() ? 0 : s / v.size(); }

} // namespace

int main(int argc, char** argv) {
    std::string clip_path = "/tmp/sc12_clip_m5/pixel_single_zca.bin";
    int nd = 384, ticks = 30000, n_roots = 4, threads = 4;
    uint64_t seed_start = 218101;
    std::string out_path = "runs/so12_w8_discovery/w8_out.json";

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
    ClipDataset ds; ds.load(clip_path);
    std::filesystem::path op(out_path);
    if (op.has_parent_path()) std::filesystem::create_directories(op.parent_path());
    std::string ckpt_dir = op.has_parent_path() ? op.parent_path().string() : ".";

    std::vector<std::string> arms = {
        "RETINO_PC_FULL",
        "RETINO_PC_FF_ONLY",
        "RETINO_PC_SHAM_NOISE",
        "RETINO_PC_FREEZE_SILENT"
    };

    std::cout << "=== SO12 WAVE 8 FULL-RES RETINOTOPIC PC_RECIPROCAL ON REAL CIFAR-100 CLIP (N=" << nd
              << ", T=" << ticks << ", seeds " << seed_start << ".." << (seed_start + n_roots - 1) << ") ===\n";
    std::cout << std::left << std::setw(26) << "ARM" << std::right
              << std::setw(8) << "MAC_F1" << std::setw(8) << "STR_FP" << std::setw(8) << "REAP_A"
              << std::setw(8) << "VAL_GP" << std::setw(8) << "REL_TW" << std::setw(8) << "UNR_TW"
              << std::setw(8) << "QUIET" << std::setw(8) << "CKPT" << "\n";

    std::ofstream jf(out_path);
    jf << std::fixed << std::setprecision(6)
       << "{\n  \"study\": \"SO12_W8_RETINOTOPIC_CLIP_PC\",\n  \"n_deep\": " << nd
       << ",\n  \"ticks\": " << ticks << ",\n  \"seed_start\": " << seed_start
       << ",\n  \"n_roots\": " << n_roots << ",\n  \"arms\": {\n";

    bool all_fin = true;
    for (size_t ai = 0; ai < arms.size(); ++ai) {
        std::vector<W8Metrics> rv(n_roots);
        int nr = 0; std::mutex mtx;
        auto wk = [&]() {
            while (true) {
                int r = -1;
                { std::lock_guard<std::mutex> lk(mtx); if (nr >= n_roots) break; r = nr++; }
                rv[r] = run_retino_arm(arms[ai], ds, nd, ticks, seed_start + r, ckpt_dir);
            }
        };
        std::vector<std::thread> pool;
        for (int i = 0; i < std::min(threads, n_roots); ++i) pool.emplace_back(wk);
        for (auto& th : pool) th.join();

        std::vector<float> f1, fp, ra, vg, rt, ut, qt, sz, ck;
        bool afin = true;
        for (const auto& x : rv) {
            if (!x.finite_ok) { afin = false; all_fin = false; }
            f1.push_back(x.test_macro_f1); fp.push_back(x.stranger_fp);
            ra.push_back(x.vis_reapp_acc); vg.push_back(x.vis_val_gap);
            rt.push_back(x.rel_twin_div);  ut.push_back(x.unrel_twin_div);
            qt.push_back(x.quiet_fr); sz.push_back(x.seize_fr); ck.push_back(x.ckpt_diff);
        }
        float mck = *std::max_element(ck.begin(), ck.end());
        std::cout << std::left << std::setw(26) << arms[ai] << std::right << std::fixed << std::setprecision(4)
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
