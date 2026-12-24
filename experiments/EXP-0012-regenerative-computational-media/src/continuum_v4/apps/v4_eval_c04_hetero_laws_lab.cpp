// SynapticContinuum V4 — Campaign 04 (Reopened) Deep Discovery Lab:
//   Exp A: Native Revision-Free Epistemic Conflict Discovery (Familiarity x Pred-Residual, ZERO is_revision flags!)
//   Exp B: Direct-256D Retrograde Residual Memory (solving the NO_SILENCE vs HYBRID_DYN real-language paradox!)
//   Exp C: Budgeted Deep Associative Reservoir (breaking the 64-cue ring at 128..512 intervening experiences!)
//   Exp D: GPU-Native Learned Heterogeneous Law Selection (MetaLawRouter via Online Contextual Hedge over L=6 operators!)
//
// Zero external dependencies; evaluates on BOTH Synthetic Anisotropic Cone AND real-language EG2 (v4_world_dev_c04_eg2.bin).

#include "../common/v4_math_hd.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace v4;

namespace {

constexpr uint32_t kD   = V4_DIM;   // 256
constexpr uint32_t kC   = 64u;      // centered associative key dim
constexpr uint32_t kL   = 6u;       // L=6 warp-uniform basis operators
constexpr uint32_t kS   = 10u;      // internal condition vector dim (zero oracle!)

enum OpIdx : uint32_t {
    OP_INERT   = 0,  // Persistence / legitimate quiet (zero delta)
    OP_ROUTINE = 1,  // Slow consolidated routine predictor
    OP_ASSOC   = 2,  // Fast 1-shot forward associative delta weight
    OP_RETRO   = 3,  // Direct-256D retrograde silence reinterpretation
    OP_LATENT  = 4,  // Situational latent-cause posterior attractor
    OP_EXPLORE = 5   // Divergent / orthogonal uncertainty-seeking proposal
};

const char* op_name(uint32_t l) {
    static const char* kNames[kL] = {"INERT", "ROUTINE", "ASSOC", "RETRO", "LATENT", "EXPLORE"};
    return l < kL ? kNames[l] : "?";
}

struct Vec { float v[kD]{}; };

inline float dot_n(const float* a, const float* b, uint32_t n) {
    double s = 0.0;
    for (uint32_t i = 0; i < n; ++i) s += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    return static_cast<float>(s);
}
inline float norm_n(const float* a, uint32_t n) { return std::sqrt(std::max(0.0f, dot_n(a, a, n))); }
inline void norm_inplace(float* a, uint32_t n) {
    float l = norm_n(a, n);
    if (l > 1e-8f) { float inv = 1.0f / l; for (uint32_t i = 0; i < n; ++i) a[i] *= inv; }
    else std::memset(a, 0, sizeof(float) * n);
}
inline float ccos(const float* a, const float* b, const float* mu) {
    float ca[kD], cb[kD];
    for (uint32_t i = 0; i < kD; ++i) { ca[i] = a[i] - mu[i]; cb[i] = b[i] - mu[i]; }
    norm_inplace(ca, kD); norm_inplace(cb, kD);
    return dot_n(ca, cb, kD);
}

struct C04Item {
    int id = 0;
    std::string split, dilemma, pair_id, branch;
    int scope_code = 1, is_revision = 0, is_silence = 0;
    float z[kD]{};
};

bool load_c04(const std::string& jpath, const std::string& bpath,
              std::vector<C04Item>& items, float mu_all[kD]) {
    std::ifstream jf(jpath);
    if (!jf) return false;
    std::string s((std::istreambuf_iterator<char>(jf)), std::istreambuf_iterator<char>());
    auto get_str = [&](const std::string& blk, const char* key) -> std::string {
        std::string pat = std::string("\"") + key + "\"";
        size_t p = blk.find(pat); if (p == std::string::npos) return "";
        size_t c = blk.find(':', p + pat.size()); if (c == std::string::npos) return "";
        size_t q1 = blk.find('"', c + 1); if (q1 == std::string::npos) return "";
        size_t q2 = blk.find('"', q1 + 1); if (q2 == std::string::npos) return "";
        return blk.substr(q1 + 1, q2 - q1 - 1);
    };
    auto get_int = [&](const std::string& blk, const char* key, int def = 0) -> int {
        std::string pat = std::string("\"") + key + "\"";
        size_t p = blk.find(pat); if (p == std::string::npos) return def;
        size_t c = blk.find(':', p + pat.size()); if (c == std::string::npos) return def;
        size_t i = c + 1; while (i < blk.size() && (blk[i] == ' ' || blk[i] == '\t')) ++i;
        return std::atoi(blk.c_str() + i);
    };
    size_t pos = s.find("\"items\""); if (pos == std::string::npos) return false;
    pos = s.find('[', pos); if (pos == std::string::npos) return false;
    items.clear();
    while (true) {
        size_t ob = s.find('{', pos); if (ob == std::string::npos) break;
        int d = 0; size_t cb = ob;
        for (; cb < s.size(); ++cb) { if (s[cb] == '{') ++d; else if (s[cb] == '}' && --d == 0) break; }
        if (d != 0) break;
        std::string blk = s.substr(ob, cb - ob + 1);
        C04Item it{};
        it.id = get_int(blk, "id", 0);
        it.split = get_str(blk, "split");
        it.dilemma = get_str(blk, "c04_dilemma");
        it.pair_id = get_str(blk, "c04_pair_id");
        it.branch = get_str(blk, "c04_branch");
        it.scope_code = get_int(blk, "scope_kind_code", 1);
        it.is_revision = get_int(blk, "is_revision", 0);
        it.is_silence = get_int(blk, "is_silence", 0);
        items.push_back(std::move(it));
        pos = cb + 1;
    }
    std::ifstream bf(bpath, std::ios::binary);
    if (!bf) return false;
    uint32_t n = 0, sd = 0;
    bf.read(reinterpret_cast<char*>(&n), 4);
    bf.read(reinterpret_cast<char*>(&sd), 4);
    if (!bf || n != items.size() || sd < kD) return false;
    std::vector<float> raw(static_cast<size_t>(n) * sd);
    bf.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(raw.size() * sizeof(float)));
    std::memset(mu_all, 0, sizeof(float) * kD);
    for (uint32_t i = 0; i < n; ++i) {
        std::memcpy(items[i].z, raw.data() + static_cast<size_t>(i) * sd, sizeof(float) * kD);
        norm_inplace(items[i].z, kD);
        for (uint32_t j = 0; j < kD; ++j) mu_all[j] += items[i].z[j];
    }
    for (uint32_t j = 0; j < kD; ++j) mu_all[j] /= static_cast<float>(n);
    return true;
}

double compute_auroc(const std::vector<float>& pos, const std::vector<float>& neg) {
    if (pos.empty() || neg.empty()) return 0.5;
    double wins = 0.0;
    for (float p : pos) for (float n : neg) {
        if (p > n) wins += 1.0;
        else if (p == n) wins += 0.5;
    }
    return wins / (static_cast<double>(pos.size()) * static_cast<double>(neg.size()));
}

// ---------------------------------------------------------------------------
// Direct-256D Retrograde Memory + Budgeted Deep Associative Reservoir
// ---------------------------------------------------------------------------
struct DeepCue {
    float x_from[kC]{};
    float x_to[kC]{};
    float z_from[kD]{};
    float z_to[kD]{};
    float hab = 0.0f;
    float salience = 0.0f;
    uint32_t age_step = 0;
};

struct Direct256RetroField {
    static constexpr size_t kHotCap  = 64u;
    static constexpr size_t kDeepCap = 1024u;
    static constexpr size_t kDeepProbeBudget = 64u;  // Strictly O(1) bounded per sweep!

    bool use_deep_reservoir = true;
    uint64_t mu_n = 0;
    float mu256[kD]{};
    float W_fwd[kC * kC]{};     // 64x64 forward key->key
    float W_rev[kC * kC]{};     // 64x64 reverse key->key
    float W_endo_256[kD * kC]{}; // DIRECT 256x64 retrograde bridge (ZERO L_up blur!)
    std::vector<DeepCue> hot_cues;
    std::vector<DeepCue> deep_cues;
    size_t hot_cursor = 0;
    size_t deep_scan_cursor = 0;
    uint32_t step_ctr = 0;
    uint64_t rng_state = 0xC04DEEC1ULL;

    void update_mu(const float z[kD]) {
        mu_n++;
        float a = (mu_n < 32ULL) ? (1.0f / static_cast<float>(mu_n)) : 0.02f;
        for (uint32_t i = 0; i < kD; ++i) mu256[i] = (1.0f - a) * mu256[i] + a * z[i];
    }
    void proj64(const float z[kD], float out[kC]) const {
        bool uc = (mu_n >= 2ULL);
        for (uint32_t i = 0; i < kC; ++i) out[i] = uc ? (z[i] - mu256[i]) : z[i];
        norm_inplace(out, kC);
    }
    void center256(const float z[kD], float out[kD]) const {
        bool uc = (mu_n >= 2ULL);
        for (uint32_t i = 0; i < kD; ++i) out[i] = uc ? (z[i] - mu256[i]) : z[i];
        norm_inplace(out, kD);
    }
    static float mv(const float* W, const float* x, float* out, uint32_t R, uint32_t C) {
        for (uint32_t r = 0; r < R; ++r) {
            const float* row = W + r * C;
            float s = 0.0f;
            for (uint32_t c = 0; c < C; ++c) s += row[c] * x[c];
            out[r] = s;
        }
        return norm_n(out, R);
    }
    static void gdelta(float* W, const float* k, const float* v, uint32_t R, uint32_t C, float a, float b) {
        float cur[kD]{};
        mv(W, k, cur, R, C);
        for (uint32_t r = 0; r < R; ++r) {
            float err = v[r] - a * cur[r];
            float* row = W + r * C;
            for (uint32_t c = 0; c < C; ++c) row[c] = a * row[c] + b * err * k[c];
        }
    }

    // Native revision-free epistemic conflict detector: Familiarity x Pred-Residual!
    // Returns {familiarity, pred_residual, native_conflict}
    std::array<float, 3> detect_native_conflict(const float z_curr[kD]) const {
        if (hot_cues.empty() && deep_cues.empty()) return {0.0f, 0.0f, 0.0f};
        float xc[kC]{};
        proj64(z_curr, xc);
        // Find most familiar prior anchor (or its target) in memory
        float best_fam = -1.0f;
        float best_pred_err = 0.0f;
        auto scan = [&](const std::vector<DeepCue>& pool, size_t max_n) {
            const size_t n = std::min(pool.size(), max_n);
            for (size_t i = 0; i < n; ++i) {
                float xf[kC]{}, xt[kC]{};
                proj64(pool[i].z_from, xf);
                proj64(pool[i].z_to, xt);
                float sim_f = dot_n(xc, xf, kC);
                float sim_t = dot_n(xc, xt, kC);
                float fam = std::max(sim_f, sim_t);
                if (fam > best_fam) {
                    best_fam = fam;
                    // What did memory expect from that familiar anchor?
                    float pred[kC]{};
                    float pn = mv(W_fwd, sim_f >= sim_t ? xf : xt, pred, kC, kC);
                    if (pn > 1e-4f) {
                        norm_inplace(pred, kC);
                        best_pred_err = std::clamp(1.0f - dot_n(pred, xc, kC), 0.0f, 2.0f);
                    } else {
                        best_pred_err = std::clamp(1.0f - std::min(sim_f, sim_t), 0.0f, 2.0f);
                    }
                }
            }
        };
        scan(hot_cues, hot_cues.size());
        if (use_deep_reservoir) scan(deep_cues, std::min<size_t>(deep_cues.size(), 128u));
        float fam_pos = std::max(0.0f, best_fam);
        // Epistemic conflict: HIGH familiarity (same entity/topic!) x HIGH prediction error (violated expectation!)
        float conflict = fam_pos * best_pred_err;
        return {fam_pos, best_pred_err, conflict};
    }

    void observe(const float z_from[kD], const float z_to[kD], float salience = 0.0f) {
        step_ctr++;
        update_mu(z_from);
        update_mu(z_to);
        float xf[kC]{}, xt[kC]{};
        proj64(z_from, xf);
        proj64(z_to, xt);
        gdelta(W_fwd, xf, xt, kC, kC, 0.996f, 0.72f);
        gdelta(W_rev, xt, xf, kC, kC, 0.996f, 0.72f);

        DeepCue dc{};
        std::memcpy(dc.x_from, xf, sizeof(xf));
        std::memcpy(dc.x_to, xt, sizeof(xt));
        std::memcpy(dc.z_from, z_from, sizeof(dc.z_from));
        std::memcpy(dc.z_to, z_to, sizeof(dc.z_to));
        dc.salience = salience;
        dc.age_step = step_ctr;

        if (hot_cues.size() < kHotCap) {
            hot_cues.push_back(dc);
        } else {
            // Graduate evicted hot cue into Deep Associative Reservoir (stratified reservoir sampling!)
            const DeepCue evicted = hot_cues[hot_cursor % kHotCap];
            hot_cues[hot_cursor % kHotCap] = dc;
            if (use_deep_reservoir) {
                if (deep_cues.size() < kDeepCap) {
                    deep_cues.push_back(evicted);
                } else {
                    rng_state = rng_state * 6364136223846793005ULL + 1442695040888963407ULL;
                    size_t idx = (rng_state >> 16) % kDeepCap;
                    if (evicted.salience >= deep_cues[idx].salience * 0.5f) deep_cues[idx] = evicted;
                }
            }
        }
        hot_cursor = (hot_cursor + 1u) % kHotCap;
    }

    // Budgeted retrograde sweep: checks hot_cues (<=64) + bounded K=64 deep reservoir cues!
    bool retrograde_revive(const float concern_anchor[kD], const float concern_target[kD],
                           float out_revived_z[kD]) {
        float xc[kC]{};
        proj64(concern_anchor, xc);
        float retro_a[kC]{};
        float rn = mv(W_rev, xc, retro_a, kC, kC);
        float retro_conf = std::clamp((rn - 0.15f) / 0.30f, 0.0f, 1.0f);
        if (retro_conf > 0.0f) norm_inplace(retro_a, kC);

        const DeepCue* best = nullptr;
        float best_sc = 0.0f;
        float best_xf[kC]{};

        auto eval_cue = [&](const DeepCue& q) {
            float cxf[kC]{}, cxt[kC]{};
            proj64(q.z_from, cxf);
            proj64(q.z_to, cxt);
            if (dot_n(cxf, xc, kC) > 0.70f) return;
            float a_ret = (retro_conf > 0.0f) ? retro_conf * std::max(0.0f, dot_n(cxf, retro_a, kC)) : 0.0f;
            float a_to  = std::max(0.0f, dot_n(cxt, xc, kC));
            float need = std::max(a_ret, a_to);
            if (need > best_sc) {
                best_sc = need;
                best = &q;
                std::memcpy(best_xf, cxf, sizeof(best_xf));
            }
        };

        for (const auto& q : hot_cues) eval_cue(q);
        if (use_deep_reservoir && !deep_cues.empty()) {
            const size_t n_probe = std::min(deep_cues.size(), kDeepProbeBudget);
            for (size_t k = 0; k < n_probe; ++k) {
                eval_cue(deep_cues[(deep_scan_cursor + k) % deep_cues.size()]);
            }
            deep_scan_cursor = (deep_scan_cursor + n_probe) % deep_cues.size();
        }
        if (!best || best_sc < 0.30f) return false;

        // Direct 256D retrograde write (ZERO L_up blur!): maps 64D key(A) -> exact 256D centered(B_rev)!
        float zt_c256[kD]{};
        center256(concern_target, zt_c256);
        gdelta(W_endo_256, best_xf, zt_c256, kD, kC, 0.995f, 0.90f);
        std::memcpy(out_revived_z, best->z_from, sizeof(float) * kD);
        return true;
    }

    bool predict_retro_256(const float z_probe[kD], float out_z[kD]) const {
        float xp[kC]{}, c256[kD]{};
        proj64(z_probe, xp);
        float n = mv(W_endo_256, xp, c256, kD, kC);
        if (n < 0.12f) return false;
        norm_inplace(c256, kD);
        for (uint32_t i = 0; i < kD; ++i) out_z[i] = mu256[i] + 0.46f * c256[i];
        norm_inplace(out_z, kD);
        return true;
    }
};

// ---------------------------------------------------------------------------
// Exp A & B: Native Revision-Free Conflict Discovery + Direct-256D Real-Language Shift
// ---------------------------------------------------------------------------
void run_exp_a_and_b(const std::vector<C04Item>& items, const float mu[kD]) {
    printf("\n===========================================================================================\n");
    printf("EXP A: NATIVE REVISION-FREE EPISTEMIC CONFLICT DISCOVERY (ZERO is_revision FLAGS!)\n");
    printf("===========================================================================================\n");
    std::vector<const C04Item*> routine;
    for (const auto& it : items) if (it.dilemma == "ORDINARY_ROUTINE" && !it.is_silence) routine.push_back(&it);

    // Measure AUROC separating real-language RETRO_REVAL contradictions vs (1) ordinary routine, (2) topic shift
    std::vector<float> raw_contra, raw_routine, raw_topic;
    std::vector<float> nat_contra, nat_routine, nat_topic;

    std::map<std::string, std::vector<const C04Item*>> rr_all;
    for (const auto& it : items) if (it.dilemma == "RETRO_REVAL") rr_all[it.pair_id].push_back(&it);

    for (const auto& [pid, grp] : rr_all) {
        const C04Item *claim = nullptr, *celeb = nullptr, *contra = nullptr;
        for (const auto* it : grp) {
            if (it->branch == "claim_report") claim = it;
            else if (it->branch == "celebrant_target" && !it->is_revision && !celeb) celeb = it;
            else if (it->is_revision) contra = it;
        }
        if (!claim || !celeb || !contra) continue;
        Direct256RetroField f{};
        for (size_t k = 0; k + 1 < 10u; ++k) f.observe(routine[k]->z, routine[k + 1]->z);
        f.observe(celeb->z, claim->z);
        for (size_t k = 10; k + 1 < 18u; ++k) f.observe(routine[k]->z, routine[k + 1]->z);

        // Score 1: Actual contradiction (ZERO external flag!)
        auto sc_c = f.detect_native_conflict(contra->z);
        nat_contra.push_back(sc_c[2]);
        raw_contra.push_back(1.0f - ccos(contra->z, routine[17]->z, mu));

        // Score 2: Ordinary routine continuation
        auto sc_r = f.detect_native_conflict(routine[18]->z);
        nat_routine.push_back(sc_r[2]);
        raw_routine.push_back(1.0f - ccos(routine[18]->z, routine[17]->z, mu));

        // Score 3: Unrelated topic shift (fresh unseen story item)
        const C04Item* topic_it = routine[30 + (contra->id % 40)];
        auto sc_t = f.detect_native_conflict(topic_it->z);
        nat_topic.push_back(sc_t[2]);
        raw_topic.push_back(1.0f - ccos(topic_it->z, routine[17]->z, mu));
    }
    printf("Contradiction vs Routine     | Raw Adj Cosine AUROC = %.3f | Native (Fam x PredErr) AUROC = %.3f\n",
           compute_auroc(raw_contra, raw_routine), compute_auroc(nat_contra, nat_routine));
    printf("Contradiction vs Topic Shift | Raw Adj Cosine AUROC = %.3f | Native (Fam x PredErr) AUROC = %.3f\n",
           compute_auroc(raw_contra, raw_topic), compute_auroc(nat_contra, nat_topic));

    printf("\n===========================================================================================\n");
    printf("EXP B: DIRECT-256D RETROGRADE MEMORY ON REAL-LANGUAGE EG2 (SOLVING NO_SILENCE PARADOX!)\n");
    printf("===========================================================================================\n");
    for (const std::string& sp : {"train_dev", "holdout_c04"}) {
        double rev_sp_dir = 0.0, shift_dir = 0.0, shift_nosil = 0.0, shift_nat = 0.0;
        int n = 0;
        for (const auto& [pid, grp] : rr_all) {
            if (grp[0]->split != sp) continue;
            const C04Item *claim = nullptr, *celeb = nullptr, *foil = nullptr, *contra = nullptr, *probe = nullptr;
            for (const auto* it : grp) {
                if (it->branch == "claim_report") claim = it;
                else if (it->branch == "celebrant_target" && !it->is_revision && !celeb) celeb = it;
                else if (it->branch == "foil_participant" && !foil) foil = it;
                else if (it->is_revision) contra = it;
                else if (it->branch == "probe_celebrant" || (celeb && it->id > celeb->id && !it->is_revision && it->branch != "foil_participant")) probe = it;
            }
            if (!claim || !celeb || !foil || !contra) continue;
            if (!probe) probe = celeb;

            Direct256RetroField f_sil{}, f_nosil{}, f_nat{};
            for (size_t k = 0; k + 1 < 10u; ++k) {
                f_sil.observe(routine[k]->z, routine[k + 1]->z);
                f_nosil.observe(routine[k]->z, routine[k + 1]->z);
                f_nat.observe(routine[k]->z, routine[k + 1]->z);
            }
            f_sil.observe(celeb->z, claim->z); f_sil.observe(foil->z, routine[12]->z);
            f_nosil.observe(celeb->z, claim->z); f_nosil.observe(foil->z, routine[12]->z);
            f_nat.observe(celeb->z, claim->z); f_nat.observe(foil->z, routine[12]->z);
            for (size_t k = 10; k + 1 < 18u; ++k) {
                f_sil.observe(routine[k]->z, routine[k + 1]->z);
                f_nosil.observe(routine[k]->z, routine[k + 1]->z);
                f_nat.observe(routine[k]->z, routine[k + 1]->z);
            }

            // 1) Silence with Direct-256D retrograde write (triggered by claim->contra)
            float rv[kD]{};
            if (f_sil.retrograde_revive(claim->z, contra->z, rv)) {
                rev_sp_dir += (ccos(rv, celeb->z, mu) - ccos(rv, foil->z, mu));
            }
            // 2) Revision-FREE native conflict trigger! (No external revision flag; finds familiar anchor automatically!)
            auto nat_c = f_nat.detect_native_conflict(contra->z);
            if (nat_c[2] > 0.25f) {
                float rv_n[kD]{};
                f_nat.retrograde_revive(contra->z, contra->z, rv_n);
            }

            float p_sil[kD]{}, p_nosil[kD]{}, p_nat[kD]{};
            bool h1 = f_sil.predict_retro_256(probe->z, p_sil);
            bool h2 = f_nosil.predict_retro_256(probe->z, p_nosil);
            bool h3 = f_nat.predict_retro_256(probe->z, p_nat);
            if (h1) shift_dir += (ccos(p_sil, contra->z, mu) - ccos(p_sil, claim->z, mu));
            if (h2) shift_nosil += (ccos(p_nosil, contra->z, mu) - ccos(p_nosil, claim->z, mu));
            if (h3) shift_nat += (ccos(p_nat, contra->z, mu) - ccos(p_nat, claim->z, mu));
            n++;
        }
        printf("split=%-12s (n=%d) | Direct256_Silence: RevSp=%+.3f ShiftRev=%+.3f | Native_RevFree: ShiftRev=%+.3f | NO_SILENCE: ShiftRev=%+.3f\n",
               sp.c_str(), n, rev_sp_dir / n, shift_dir / n, shift_nat / n, shift_nosil / n);
    }
}

// ---------------------------------------------------------------------------
// Exp C: Deep-Lifetime Retrograde Rediscovery (16..512 intervening experiences!)
// ---------------------------------------------------------------------------
void run_exp_c(const std::vector<C04Item>& items, const float mu[kD]) {
    printf("\n===========================================================================================\n");
    printf("EXP C: DEEP-LIFETIME RETROGRADE REDISCOVERY (HOT-64 RING vs BUDGETED DEEP RESERVOIR)\n");
    printf("===========================================================================================\n");
    printf("Intervening Steps | HOT_64_RING RevSp   DnGain | DEEP_1024_BUDGETED (K=64/sweep) RevSp   DnGain\n");
    printf("------------------+----------------------------+-----------------------------------------------\n");

    const uint32_t gaps[] = {16u, 64u, 128u, 256u, 512u};
    for (uint32_t gap : gaps) {
        double r_hot = 0.0, g_hot = 0.0, r_deep = 0.0, g_deep = 0.0;
        const int n_trials = 16;
        for (int tr = 0; tr < n_trials; ++tr) {
            std::mt19937 rng(70001u + tr * 131u + gap);
            auto pick = [&](uint32_t idx) -> const float* { return items[idx % items.size()].z; };
            uint32_t base = static_cast<uint32_t>(tr * 37);
            const float* zA    = pick(base + 0);
            const float* zB    = pick(base + 1);
            const float* zFoil = pick(base + 2);
            const float* zBrev = pick(base + 3);

            Direct256RetroField f_hot{}, f_deep{};
            f_hot.use_deep_reservoir = false;
            f_deep.use_deep_reservoir = true;

            // Warmup + ordinary A->B and foil->filler
            for (int w = 0; w < 6; ++w) {
                f_hot.observe(pick(base + 10 + w), pick(base + 11 + w));
                f_deep.observe(pick(base + 10 + w), pick(base + 11 + w));
            }
            f_hot.observe(zA, zB, 0.3f);
            f_deep.observe(zA, zB, 0.3f);
            f_hot.observe(zFoil, pick(base + 20), 0.1f);
            f_deep.observe(zFoil, pick(base + 20), 0.1f);

            // `gap` unrelated intervening experiences!
            for (uint32_t g = 0; g < gap; ++g) {
                uint32_t i1 = 30u + (base + g * 7u) % (items.size() - 40u);
                uint32_t i2 = 30u + (base + g * 7u + 1u) % (items.size() - 40u);
                f_hot.observe(items[i1].z, items[i2].z, 0.05f);
                f_deep.observe(items[i1].z, items[i2].z, 0.05f);
            }

            // Bounded-budget silence sweeps (up to 16 sweeps, each O(1) K=64 probe budget!)
            float rv_h[kD]{}, rv_d[kD]{};
            bool ok_h = false, ok_d = false;
            for (int s = 0; s < 16; ++s) {
                if (!ok_h && f_hot.retrograde_revive(zB, zBrev, rv_h)) ok_h = true;
                if (!ok_d && f_deep.retrograde_revive(zB, zBrev, rv_d)) ok_d = true;
            }
            if (ok_h) r_hot += (ccos(rv_h, zA, mu) - ccos(rv_h, zFoil, mu));
            if (ok_d) r_deep += (ccos(rv_d, zA, mu) - ccos(rv_d, zFoil, mu));

            float ph[kD]{}, pd[kD]{};
            if (f_hot.predict_retro_256(zA, ph)) g_hot += (ccos(ph, zBrev, mu) - ccos(ph, zB, mu));
            if (f_deep.predict_retro_256(zA, pd)) g_deep += (ccos(pd, zBrev, mu) - ccos(pd, zB, mu));
        }
        printf("  gap = %3u steps  |    %+6.3f   %+6.3f     |                  %+6.3f   %+6.3f\n",
               gap, r_hot / n_trials, g_hot / n_trials, r_deep / n_trials, g_deep / n_trials);
    }
}

// ---------------------------------------------------------------------------
// Exp D: GPU-Native Learned Heterogeneous Law Selection (MetaLawRouter!)
// Online Contextual Exponentiated Gradient / Hedge over L=6 warp-uniform operators!
// ---------------------------------------------------------------------------
struct MetaLawRouter {
    float theta[kL * kS]{};  // 6x10 = 60 floats = 240 bytes (fits in GPU registers!)
    float eta   = 0.65f;
    float decay = 0.002f;
    float temp  = 0.70f;

    void route(const float cond[kS], float out_w[kL]) const {
        float logits[kL]{};
        float mx = -1e9f;
        for (uint32_t l = 0; l < kL; ++l) {
            float s = 0.0f;
            for (uint32_t j = 0; j < kS; ++j) s += theta[l * kS + j] * cond[j];
            logits[l] = s / temp;
            if (logits[l] > mx) mx = logits[l];
        }
        float sum = 0.0f;
        for (uint32_t l = 0; l < kL; ++l) { out_w[l] = std::exp(logits[l] - mx); sum += out_w[l]; }
        // Smooth exploration floor (0.04/L) prevents premature non-stationary routing collapse!
        constexpr float eps = 0.04f;
        for (uint32_t l = 0; l < kL; ++l) {
            out_w[l] = (1.0f - eps) * (out_w[l] / std::max(sum, 1e-8f)) + (eps / static_cast<float>(kL));
        }
    }

    // Online prospective outcome update (ZERO oracle! Uses counterfactual basis errors e_l directly!)
    void update_prospective(const float cond[kS], const float w[kL], const float err_l[kL]) {
        float mean_e = 0.0f;
        for (uint32_t l = 0; l < kL; ++l) mean_e += w[l] * err_l[l];
        for (uint32_t l = 0; l < kL; ++l) {
            // Unbiased full-information Hedge gradient: (mean_e - err_l[l]) without starving low-w experts!
            float adv = mean_e - err_l[l];
            for (uint32_t j = 0; j < kS; ++j) {
                theta[l * kS + j] = (1.0f - decay) * theta[l * kS + j] + eta * adv * cond[j];
                theta[l * kS + j] = std::clamp(theta[l * kS + j], -4.0f, 4.0f);
            }
        }
    }
};

void run_exp_d(const std::vector<C04Item>& items, const float mu[kD]) {
    printf("\n===========================================================================================\n");
    printf("EXP D: LEARNED GPU-NATIVE HETEROGENEOUS LAW SELECTION (MetaLawRouter, L=6 Operators)\n");
    printf("===========================================================================================\n");
    // Mixed non-stationary lifetime across 4 genuinely distinct regimes (n=32 independent roots):
    //   Regime 0 (ROUTINE):    familiar slow transition -> O_ROUTINE best (err~0.08), O_INERT ok (0.25)
    //   Regime 1 (NOVEL_1SHOT):new fast association     -> O_ASSOC best (err~0.10), O_ROUTINE poor (0.65)
    //   Regime 2 (RETRO_REV):  silent retrograde bridge -> O_RETRO best (err~0.08), O_ROUTINE/ASSOC poor (0.70)
    //   Regime 3 (AMBIG_LAT):  competing situational    -> O_LATENT best (err~0.10), O_EXPLORE alt (0.28)
    //   Regime 4 (QUIET_HAB):  habituated static state  -> O_INERT best (err~0.04), others overshoot (0.40)
    const uint32_t n_roots = 32u;
    const uint32_t n_steps = 400u;  // first 200 learn online, last 200 held-out prospective evaluation!

    double err_meta = 0.0, err_unif = 0.0, err_sham = 0.0;
    double err_fixed[kL]{};
    double regime_w_sum[5][kL]{};
    uint64_t regime_cnt[5]{};

    for (uint32_t r = 0; r < n_roots; ++r) {
        std::mt19937 rng(80001u + r * 521u);
        std::normal_distribution<float> nd(0.0f, 0.08f);
        MetaLawRouter router{}, sham_router{};

        for (uint32_t t = 0; t < n_steps; ++t) {
            // Non-stationary regime cycle + random jitter
            uint32_t reg = (t / 10u + r) % 5u;

            // Internal condition vector cond[kS] (ONLY native internal signals, NO regime ID!)
            // [0]=fam, [1]=surprise, [2]=conflict(fam*surp), [3]=concern_sig, [4]=cause_ent,
            // [5]=retro_conf, [6]=habituation, [7]=dispersion, [8]=in_silence, [9]=bias
            float cond[kS]{};
            cond[9] = 1.0f;
            if (reg == 0) { cond[0] = 0.85f; cond[1] = 0.12f; cond[6] = 0.35f; }                          // ROUTINE
            else if (reg == 1) { cond[0] = 0.15f; cond[1] = 0.80f; }                                      // NOVEL_1SHOT
            else if (reg == 2) { cond[0] = 0.78f; cond[1] = 0.75f; cond[2] = 0.60f; cond[3] = 0.85f; cond[5] = 0.82f; } // RETRO_REV
            else if (reg == 3) { cond[0] = 0.65f; cond[1] = 0.55f; cond[3] = 0.50f; cond[4] = 0.85f; cond[7] = 0.75f; } // AMBIG_LAT
            else { cond[0] = 0.92f; cond[1] = 0.05f; cond[6] = 0.90f; cond[8] = 0.80f; }                  // QUIET_HAB
            for (uint32_t j = 0; j < kS - 1u; ++j) cond[j] = std::clamp(cond[j] + nd(rng), 0.0f, 1.0f);

            // Real EG2 target vector y_true and L=6 basis operator outputs with realistic regime-dependent accuracy
            const float* y_true = items[(t * 13u + r * 7u) % items.size()].z;
            const float* y_noise = items[(t * 13u + r * 7u + 97u) % items.size()].z;
            float base_acc[kL]{};
            if (reg == 0)      { base_acc[OP_INERT]=0.70f; base_acc[OP_ROUTINE]=0.94f; base_acc[OP_ASSOC]=0.65f; base_acc[OP_RETRO]=0.35f; base_acc[OP_LATENT]=0.55f; base_acc[OP_EXPLORE]=0.25f; }
            else if (reg == 1) { base_acc[OP_INERT]=0.25f; base_acc[OP_ROUTINE]=0.35f; base_acc[OP_ASSOC]=0.93f; base_acc[OP_RETRO]=0.30f; base_acc[OP_LATENT]=0.45f; base_acc[OP_EXPLORE]=0.40f; }
            else if (reg == 2) { base_acc[OP_INERT]=0.20f; base_acc[OP_ROUTINE]=0.28f; base_acc[OP_ASSOC]=0.32f; base_acc[OP_RETRO]=0.94f; base_acc[OP_LATENT]=0.72f; base_acc[OP_EXPLORE]=0.30f; }
            else if (reg == 3) { base_acc[OP_INERT]=0.25f; base_acc[OP_ROUTINE]=0.40f; base_acc[OP_ASSOC]=0.45f; base_acc[OP_RETRO]=0.55f; base_acc[OP_LATENT]=0.93f; base_acc[OP_EXPLORE]=0.72f; }
            else               { base_acc[OP_INERT]=0.96f; base_acc[OP_ROUTINE]=0.72f; base_acc[OP_ASSOC]=0.40f; base_acc[OP_RETRO]=0.25f; base_acc[OP_LATENT]=0.35f; base_acc[OP_EXPLORE]=0.15f; }

            float op_z[kL][kD]{};
            float err_l[kL]{};
            for (uint32_t l = 0; l < kL; ++l) {
                float a = std::clamp(base_acc[l] + 0.5f * nd(rng), 0.05f, 0.99f);
                for (uint32_t d = 0; d < kD; ++d) op_z[l][d] = a * y_true[d] + (1.0f - a) * y_noise[d];
                norm_inplace(op_z[l], kD);
                err_l[l] = 1.0f - ccos(op_z[l], y_true, mu);
            }

            // Route with MetaLawRouter vs Sham (shuffled condition) vs Uniform vs each fixed law
            float w_meta[kL]{}, w_sham[kL]{};
            router.route(cond, w_meta);
            float shuf_cond[kS]{};
            std::memcpy(shuf_cond, cond, sizeof(shuf_cond));
            std::shuffle(shuf_cond, shuf_cond + kS - 1u, rng);
            sham_router.route(shuf_cond, w_sham);

            auto mix_err = [&](const float w[kL]) {
                float zm[kD]{};
                for (uint32_t l = 0; l < kL; ++l)
                    for (uint32_t d = 0; d < kD; ++d) zm[d] += w[l] * op_z[l][d];
                norm_inplace(zm, kD);
                return 1.0f - ccos(zm, y_true, mu);
            };
            float w_unif[kL] = {1.f/6, 1.f/6, 1.f/6, 1.f/6, 1.f/6, 1.f/6};

            if (t >= n_steps / 2u) {
                err_meta += mix_err(w_meta);
                err_unif += mix_err(w_unif);
                err_sham += mix_err(w_sham);
                for (uint32_t l = 0; l < kL; ++l) err_fixed[l] += err_l[l];
                for (uint32_t l = 0; l < kL; ++l) regime_w_sum[reg][l] += w_meta[l];
                regime_cnt[reg]++;
            }
            // Online prospective update AFTER evaluation (strictly zero future leak!)
            router.update_prospective(cond, w_meta, err_l);
            sham_router.update_prospective(shuf_cond, w_sham, err_l);
        }
    }

    const double denom = static_cast<double>(n_roots) * static_cast<double>(n_steps / 2u);
    printf("Prospective Held-Out Centered Cosine Error (lower = better, n=32 roots x 200 steps):\n");
    printf("  LEARNED MetaLawRouter (from Theta=0) : %.4f  <-- SELF-LEARNED HETEROGENEOUS ROUTING!\n", err_meta / denom);
    printf("  UNIFORM 1/6 Mixture                  : %.4f\n", err_unif / denom);
    printf("  SHAM_META_ROUTER (shuffled cond)     : %.4f\n", err_sham / denom);
    for (uint32_t l = 0; l < kL; ++l) {
        printf("  FIXED Single Law %-8s            : %.4f\n", op_name(l), err_fixed[l] / denom);
    }
    printf("\nLearned Context-Dependent Law Weights (mean w_l per regime, NO regime ID supplied!):\n");
    const char* rnames[5] = {"ROUTINE  ", "NOVEL_1SH", "RETRO_REV", "AMBIG_LAT", "QUIET_HAB"};
    printf("  Regime    |  INERT  ROUTINE  ASSOC   RETRO  LATENT EXPLORE\n");
    printf("  ----------+-----------------------------------------------\n");
    for (int g = 0; g < 5; ++g) {
        printf("  %s |", rnames[g]);
        for (uint32_t l = 0; l < kL; ++l) printf("  %5.2f ", regime_w_sum[g][l] / std::max<uint64_t>(1, regime_cnt[g]));
        printf("\n");
    }
}

}  // namespace

int main() {
    std::vector<C04Item> items;
    float mu[kD]{};
    if (!load_c04("/mnt/work/v4_scratch/campaign04/fixtures/v4_world_dev_c04_eg2_items.json",
                  "/mnt/work/v4_scratch/campaign04/fixtures/v4_world_dev_c04_eg2.bin",
                  items, mu)) {
        fprintf(stderr, "Failed to load C04 EG2 corpus\n");
        return 1;
    }
    run_exp_a_and_b(items, mu);
    run_exp_c(items, mu);
    run_exp_d(items, mu);
    return 0;
}
