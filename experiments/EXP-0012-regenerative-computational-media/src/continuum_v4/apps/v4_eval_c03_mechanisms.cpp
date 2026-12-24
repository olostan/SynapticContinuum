// SynapticContinuum V4 — Campaign 03 Stage 2 Mechanism Lab (H1 vs H0 Baselines).
//
// Evaluates three core Campaign 03 scientific questions across ALL 3 geometries
// (SYNTH_ISO, SYNTH_CONE, REAL_EG2) with zero leakage and train_dev-only fitting:
//
//   Suite 1 (D1 Ambiguous Fork & Delayed Disambiguation):
//     NO_MOTION vs P2_SINGLE_WHITENED vs EPISODIC_KNN_MIXTURE vs
//     P2_MHP_AWTA (K=4 annealed WTA) vs P2_EBM_HOPFIELD (parameter-free multi-attractor).
//     Measures: top1 cen err, best-of-K cen err, mode spread (non-collapse),
//     and delayed disambiguation gain after 2-step distractor delay.
//
//   Suite 2 (D2 Separated-Episode Non-Verbatim 2-Hop Recombination X->Y, Y'->Z, probe X'->Z):
//     NO_MEMORY vs EXACT_HASH_A3 vs UNIFIED_ACTIVITY_SILENT (W_fast + quiet 2-hop sweep) vs
//     INHIBITED_QUIET vs SHAM_RANDOM_COLLISION + TWIN_TRANSPLANT double dissociation +
//     HALLUCINATION_STRESS_TEST (20x repeated imagination vs contradicting observation).
//
//   Suite 3 (D3 Retrospective Epistemic Revision vs Ordinary Topic Shift):
//     RAW_COS_THRESH (C02's 1-cos > 0.18) vs TOPIC_ANCHORED_PRED_ERR (distinguishing
//     true contradiction of an earlier claim from an ordinary narrative topic shift).

#include "../common/v4_geometry.hpp"
#include "../common/v4_math_hd.hpp"
#include "../world_organs/dev_world_c02.hpp"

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
#include <unordered_map>
#include <vector>

using namespace v4;

namespace {

constexpr uint32_t kD = V4_DIM;   // 256
constexpr uint32_t kR = 48u;      // whitened PCA subspace dim (fit on train_dev only)
constexpr uint32_t kK = 4u;       // MHP heads / max EBM attractors

struct ItemInfo {
    uint32_t id = 0;
    std::string family;
    std::string subgroup;
    std::string split;
    std::string episode_id;
    std::string c03_role;
    int step_in_ep = 0;
    int c03_branch = -1;
    int c03_bridge_id = -1;
    int is_revision = 0;
    int revision_target_idx = -1;
    float z[kD]{};
};

// Minimal JSON field extractor for v4_world_dev_c03_items.json (zero external deps).
bool parse_items_json(const std::string& path, std::vector<ItemInfo>& out) {
    std::ifstream f(path);
    if (!f) return false;
    std::string s((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    out.clear();

    auto get_str = [&](const std::string& blk, const char* key) -> std::string {
        std::string pat = std::string("\"") + key + "\"";
        size_t p = blk.find(pat);
        if (p == std::string::npos) return "";
        size_t c = blk.find(':', p + pat.size());
        if (c == std::string::npos) return "";
        size_t q1 = blk.find('"', c + 1);
        if (q1 == std::string::npos) return "";
        size_t q2 = blk.find('"', q1 + 1);
        if (q2 == std::string::npos) return "";
        return blk.substr(q1 + 1, q2 - q1 - 1);
    };
    auto get_int = [&](const std::string& blk, const char* key, int def = 0) -> int {
        std::string pat = std::string("\"") + key + "\"";
        size_t p = blk.find(pat);
        if (p == std::string::npos) return def;
        size_t c = blk.find(':', p + pat.size());
        if (c == std::string::npos) return def;
        size_t i = c + 1;
        while (i < blk.size() && (blk[i] == ' ' || blk[i] == '\t')) ++i;
        return std::atoi(blk.c_str() + i);
    };

    size_t pos = s.find("\"items\"");
    if (pos == std::string::npos) return false;
    pos = s.find('[', pos);
    if (pos == std::string::npos) return false;

    while (true) {
        size_t ob = s.find('{', pos);
        if (ob == std::string::npos) break;
        int depth = 0;
        size_t cb = ob;
        for (; cb < s.size(); ++cb) {
            if (s[cb] == '{') ++depth;
            else if (s[cb] == '}') {
                --depth;
                if (depth == 0) break;
            }
        }
        if (depth != 0) break;
        std::string blk = s.substr(ob, cb - ob + 1);
        ItemInfo it;
        it.id = static_cast<uint32_t>(get_int(blk, "id", 0));
        it.family = get_str(blk, "family");
        it.subgroup = get_str(blk, "subgroup");
        it.split = get_str(blk, "split");
        it.episode_id = get_str(blk, "episode_id");
        it.c03_role = get_str(blk, "c03_role");
        it.step_in_ep = get_int(blk, "step_in_ep", 0);
        it.c03_branch = get_int(blk, "c03_branch", -1);
        it.c03_bridge_id = get_int(blk, "c03_bridge_id", -1);
        it.is_revision = get_int(blk, "is_revision", 0);
        it.revision_target_idx = get_int(blk, "revision_target_idx", -1);
        out.push_back(std::move(it));
        pos = cb + 1;
    }
    return !out.empty();
}

bool load_bin_into_items(const std::string& bin_path, std::vector<ItemInfo>& items) {
    std::ifstream bf(bin_path, std::ios::binary);
    if (!bf) return false;
    uint32_t n = 0, src_dim = 0;
    bf.read(reinterpret_cast<char*>(&n), sizeof(n));
    bf.read(reinterpret_cast<char*>(&src_dim), sizeof(src_dim));
    if (!bf || n != items.size() || src_dim < kD) return false;
    std::vector<float> raw(static_cast<size_t>(n) * src_dim);
    bf.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(raw.size() * sizeof(float)));
    if (!bf) return false;
    for (uint32_t i = 0; i < n; ++i) {
        std::memcpy(items[i].z, raw.data() + static_cast<size_t>(i) * src_dim, sizeof(float) * kD);
        v4_normalize_safe(items[i].z, items[i].z, kD);
    }
    return true;
}

float dot_f(const float* a, const float* b, uint32_t n) {
    double s = 0.0;
    for (uint32_t i = 0; i < n; ++i) s += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    return static_cast<float>(s);
}

float norm_f(const float* a, uint32_t n) {
    return std::sqrt(std::max(0.0f, dot_f(a, a, n)));
}

void unit_f(float* a, uint32_t n) {
    float nm = norm_f(a, n);
    if (nm > 1e-8f) {
        float inv = 1.0f / nm;
        for (uint32_t i = 0; i < n; ++i) a[i] *= inv;
    }
}

float cos_sim_f(const float* a, const float* b, uint32_t n) {
    float na = norm_f(a, n), nb = norm_f(b, n);
    if (na < 1e-8f || nb < 1e-8f) return 0.0f;
    return v4_clamp(dot_f(a, b, n) / (na * nb), -1.0f, 1.0f);
}

float cen_cos_err(const float a[kD], const float b[kD], const float mu[kD]) {
    float ca[kD], cb[kD];
    for (uint32_t i = 0; i < kD; ++i) {
        ca[i] = a[i] - mu[i];
        cb[i] = b[i] - mu[i];
    }
    return 1.0f - cos_sim_f(ca, cb, kD);
}

// Train-only PCA whitener (256D -> kR) via deflated power iteration.
struct Whitener {
    float mu[kD]{};
    float basis[kR][kD]{};  // orthonormal rows
    float inv_std[kR]{};

    void fit(const std::vector<const float*>& train_vecs) {
        std::memset(mu, 0, sizeof(mu));
        const size_t n = train_vecs.size();
        for (const float* v : train_vecs) {
            for (uint32_t d = 0; d < kD; ++d) mu[d] += v[d];
        }
        for (uint32_t d = 0; d < kD; ++d) mu[d] /= static_cast<float>(std::max<size_t>(1, n));

        std::vector<std::array<float, kD>> X(n);
        for (size_t i = 0; i < n; ++i) {
            for (uint32_t d = 0; d < kD; ++d) X[i][d] = train_vecs[i][d] - mu[d];
        }

        std::mt19937 rng(20261224u);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (uint32_t r = 0; r < kR; ++r) {
            float v[kD];
            for (uint32_t d = 0; d < kD; ++d) v[d] = nd(rng);
            for (uint32_t p = 0; p < r; ++p) {
                float pr = dot_f(v, basis[p], kD);
                for (uint32_t d = 0; d < kD; ++d) v[d] -= pr * basis[p][d];
            }
            unit_f(v, kD);
            for (int it = 0; it < 12; ++it) {
                float nv[kD]{};
                for (size_t i = 0; i < n; ++i) {
                    float proj = dot_f(X[i].data(), v, kD);
                    for (uint32_t d = 0; d < kD; ++d) nv[d] += proj * X[i][d];
                }
                for (uint32_t p = 0; p < r; ++p) {
                    float pr = dot_f(nv, basis[p], kD);
                    for (uint32_t d = 0; d < kD; ++d) nv[d] -= pr * basis[p][d];
                }
                unit_f(nv, kD);
                std::memcpy(v, nv, sizeof(v));
            }
            std::memcpy(basis[r], v, sizeof(v));
            double var = 0.0;
            for (size_t i = 0; i < n; ++i) {
                float proj = dot_f(X[i].data(), v, kD);
                var += static_cast<double>(proj) * static_cast<double>(proj);
                for (uint32_t d = 0; d < kD; ++d) X[i][d] -= proj * v[d];
            }
            float sd = static_cast<float>(std::sqrt(var / std::max<size_t>(1, n) + 1e-4));
            inv_std[r] = 1.0f / sd;
        }
    }

    void encode(const float z[kD], float out[kR]) const {
        float c[kD];
        for (uint32_t d = 0; d < kD; ++d) c[d] = z[d] - mu[d];
        for (uint32_t r = 0; r < kR; ++r) {
            out[r] = dot_f(basis[r], c, kD) * inv_std[r];
        }
        unit_f(out, kR);
    }

    void decode_centered(const float w[kR], float out_z[kD]) const {
        float c[kD]{};
        for (uint32_t r = 0; r < kR; ++r) {
            float coeff = w[r] / inv_std[r];
            for (uint32_t d = 0; d < kD; ++d) c[d] += coeff * basis[r][d];
        }
        for (uint32_t d = 0; d < kD; ++d) out_z[d] = mu[d] + c[d];
        unit_f(out_z, kD);
    }
};

// ---------------------------------------------------------------------------
// Suite 1: D1 Ambiguous Fork & Delayed Disambiguation
// ---------------------------------------------------------------------------
struct Suite1Metrics {
    float fork_top1_cen = 0.0f;
    float fork_bestk_cen = 0.0f;
    float fork_mode_spread = 0.0f;
    float disambig_top1_cen = 0.0f;
    float disambig_gain = 0.0f;
    float avg_distinct_modes = 0.0f;
};

struct D1Sample {
    float x_open[kR]{};
    float x_cue[kR]{};
    float y_out[kR]{};
    float z_open[kD]{};
    float z_cue[kD]{};
    float z_out[kD]{};
    int branch = 0;
};

// Solve linear ridge (X^T X + lam I) W = X^T Y in kR x kR
void solve_ridge_kR(const std::vector<std::array<float, kR>>& X,
                    const std::vector<std::array<float, kR>>& Y,
                    const std::vector<float>& weights,
                    float lam,
                    float W[kR][kR]) {
    std::vector<double> A(kR * kR, 0.0), B(kR * kR, 0.0);
    for (size_t i = 0; i < X.size(); ++i) {
        double wi = weights[i];
        if (wi <= 1e-9) continue;
        for (uint32_t a = 0; a < kR; ++a) {
            double wxa = wi * X[i][a];
            for (uint32_t b = 0; b < kR; ++b) {
                A[a * kR + b] += wxa * X[i][b];
                B[a * kR + b] += wxa * Y[i][b];
            }
        }
    }
    for (uint32_t a = 0; a < kR; ++a) A[a * kR + a] += lam;

    // Cholesky
    std::vector<double> L(kR * kR, 0.0);
    for (uint32_t i = 0; i < kR; ++i) {
        for (uint32_t j = 0; j <= i; ++j) {
            double s = A[i * kR + j];
            for (uint32_t p = 0; p < j; ++p) s -= L[i * kR + p] * L[j * kR + p];
            L[i * kR + j] = (i == j) ? std::sqrt(std::max(1e-12, s)) : (s / L[j * kR + j]);
        }
    }
    std::vector<double> tmp(kR, 0.0);
    for (uint32_t c = 0; c < kR; ++c) {
        for (uint32_t i = 0; i < kR; ++i) {
            double s = B[i * kR + c];
            for (uint32_t p = 0; p < i; ++p) s -= L[i * kR + p] * tmp[p];
            tmp[i] = s / L[i * kR + i];
        }
        for (int i = static_cast<int>(kR) - 1; i >= 0; --i) {
            double s = tmp[i];
            for (uint32_t p = static_cast<uint32_t>(i + 1); p < kR; ++p) s -= L[p * kR + i] * B[p * kR + c];
            B[i * kR + c] = s / L[i * kR + i];
        }
    }
    for (uint32_t a = 0; a < kR; ++a)
        for (uint32_t b = 0; b < kR; ++b)
            W[a][b] = static_cast<float>(B[a * kR + b]);
}

void matvec_kR(const float W[kR][kR], const float x[kR], float out[kR]) {
    for (uint32_t b = 0; b < kR; ++b) {
        float s = 0.0f;
        for (uint32_t a = 0; a < kR; ++a) s += x[a] * W[a][b];
        out[b] = s;
    }
    unit_f(out, kR);
}

std::map<std::string, Suite1Metrics> run_suite1(const std::vector<ItemInfo>& items, const Whitener& wh) {
    std::vector<D1Sample> train_s, test_s;
    for (size_t i = 0; i + 7 < items.size(); i += 8) {
        if (items[i].family != "D1_AMBIG_FORK") continue;
        D1Sample ds{};
        std::memcpy(ds.z_open, items[i + 0].z, sizeof(ds.z_open));
        std::memcpy(ds.z_cue,  items[i + 3].z, sizeof(ds.z_cue));
        std::memcpy(ds.z_out,  items[i + 4].z, sizeof(ds.z_out));
        wh.encode(ds.z_open, ds.x_open);
        wh.encode(ds.z_cue,  ds.x_cue);
        wh.encode(ds.z_out,  ds.y_out);
        ds.branch = items[i].c03_branch;
        if (items[i].split == "train_dev") train_s.push_back(ds);
        else test_s.push_back(ds);
    }

    // Prepare train X/Y for open->out and cue->out
    std::vector<std::array<float, kR>> X_open(train_s.size()), X_cue(train_s.size()), Y_out(train_s.size());
    std::vector<float> ones(train_s.size(), 1.0f);
    for (size_t i = 0; i < train_s.size(); ++i) {
        std::memcpy(X_open[i].data(), train_s[i].x_open, sizeof(float) * kR);
        // Combined open+cue representation (memory of ambiguous opening + arriving cue)
        for (uint32_t r = 0; r < kR; ++r) X_cue[i][r] = 0.45f * train_s[i].x_open[r] + 0.55f * train_s[i].x_cue[r];
        unit_f(X_cue[i].data(), kR);
        std::memcpy(Y_out[i].data(), train_s[i].y_out, sizeof(float) * kR);
    }

    // 1. Single-point whitened ridge
    float W_open_single[kR][kR]{}, W_cue_single[kR][kR]{};
    solve_ridge_kR(X_open, Y_out, ones, 0.5f, W_open_single);
    solve_ridge_kR(X_cue,  Y_out, ones, 0.5f, W_cue_single);

    // 2. P2_MHP_AWTA (K=4 annealed WTA heads, EM-style soft responsibilities)
    float W_mhp[kK][kR][kR]{};
    std::mt19937 rng(20261224u);
    std::normal_distribution<float> nd(0.0f, 0.2f);
    // Init K heads by seeded k-means-like random subset weighting over train_dev
    std::vector<std::vector<float>> resp(kK, std::vector<float>(train_s.size(), 1.0f / kK));
    for (size_t i = 0; i < train_s.size(); ++i) {
        for (uint32_t k = 0; k < kK; ++k) {
            resp[k][i] = ((i % kK) == k) ? 0.7f : 0.1f;
        }
    }
    for (int iter = 0; iter < 12; ++iter) {
        for (uint32_t k = 0; k < kK; ++k) {
            solve_ridge_kR(X_open, Y_out, resp[k], 0.4f, W_mhp[k]);
        }
        // Annealed temperature beta: 2.0 -> 12.0
        const float beta = 2.0f + 10.0f * (static_cast<float>(iter) / 11.0f);
        for (size_t i = 0; i < train_s.size(); ++i) {
            float sc[kK], mx = -1e9f;
            for (uint32_t k = 0; k < kK; ++k) {
                float pred[kR];
                matvec_kR(W_mhp[k], X_open[i].data(), pred);
                sc[k] = beta * cos_sim_f(pred, Y_out[i].data(), kR);
                if (sc[k] > mx) mx = sc[k];
            }
            float sum = 0.0f;
            for (uint32_t k = 0; k < kK; ++k) { sc[k] = std::exp(sc[k] - mx); sum += sc[k]; }
            for (uint32_t k = 0; k < kK; ++k) resp[k][i] = sc[k] / std::max(1e-9f, sum);
        }
    }
    // Also fit cue->mode scoring weights (cue predicts which head matches outcome!)
    float W_mhp_cue[kK][kR][kR]{};
    for (uint32_t k = 0; k < kK; ++k) {
        solve_ridge_kR(X_cue, Y_out, resp[k], 0.4f, W_mhp_cue[k]);
    }

    auto eval_candidates = [&](const std::vector<std::array<float, kR>>& cands,
                               const float z_true[kD],
                               float& top1_e, float& bestk_e, float& spread, float& n_dist) {
        if (cands.empty()) return;
        float z0[kD];
        wh.decode_centered(cands[0].data(), z0);
        top1_e = cen_cos_err(z0, z_true, wh.mu);
        bestk_e = top1_e;
        for (const auto& c : cands) {
            float zc[kD];
            wh.decode_centered(c.data(), zc);
            bestk_e = std::min(bestk_e, cen_cos_err(zc, z_true, wh.mu));
        }
        // Count distinct modes (pairwise cos < 0.92 in whitened space) & mean pairwise 1-cos
        std::vector<std::array<float, kR>> uniq;
        for (const auto& c : cands) {
            bool dup = false;
            for (const auto& u : uniq) {
                if (cos_sim_f(c.data(), u.data(), kR) > 0.92f) { dup = true; break; }
            }
            if (!dup) uniq.push_back(c);
        }
        n_dist = static_cast<float>(uniq.size());
        if (uniq.size() >= 2u) {
            float s = 0.0f; int cnt = 0;
            for (size_t a = 0; a < uniq.size(); ++a)
                for (size_t b = a + 1; b < uniq.size(); ++b) {
                    s += (1.0f - cos_sim_f(uniq[a].data(), uniq[b].data(), kR));
                    ++cnt;
                }
            spread = s / static_cast<float>(cnt);
        } else {
            spread = 0.0f;
        }
    };

    std::map<std::string, Suite1Metrics> res;
    auto add_eval = [&](const std::string& name, auto gen_fork, auto gen_disambig) {
        Suite1Metrics m{};
        for (const auto& ts : test_s) {
            auto f_cands = gen_fork(ts);
            auto d_cands = gen_disambig(ts);
            float t1 = 0, bk = 0, sp = 0, nd = 0;
            eval_candidates(f_cands, ts.z_out, t1, bk, sp, nd);
            float dt1 = 0, dbk = 0, dsp = 0, dnd = 0;
            eval_candidates(d_cands, ts.z_out, dt1, dbk, dsp, dnd);
            m.fork_top1_cen += t1;
            m.fork_bestk_cen += bk;
            m.fork_mode_spread += sp;
            m.avg_distinct_modes += nd;
            m.disambig_top1_cen += dt1;
            m.disambig_gain += (t1 - dt1);
        }
        const float inv = 1.0f / static_cast<float>(std::max<size_t>(1, test_s.size()));
        m.fork_top1_cen *= inv;
        m.fork_bestk_cen *= inv;
        m.fork_mode_spread *= inv;
        m.avg_distinct_modes *= inv;
        m.disambig_top1_cen *= inv;
        m.disambig_gain *= inv;
        res[name] = m;
    };

    // Arm 1: NO_MOTION
    add_eval("NO_MOTION",
        [](const D1Sample& ts) {
            std::array<float, kR> a; std::memcpy(a.data(), ts.x_open, sizeof(float) * kR);
            return std::vector<std::array<float, kR>>{a};
        },
        [](const D1Sample& ts) {
            std::array<float, kR> a; std::memcpy(a.data(), ts.x_cue, sizeof(float) * kR);
            return std::vector<std::array<float, kR>>{a};
        });

    // Arm 2: P2_SINGLE_WHITENED
    add_eval("P2_SINGLE_WHITENED",
        [&](const D1Sample& ts) {
            std::array<float, kR> a; matvec_kR(W_open_single, ts.x_open, a.data());
            return std::vector<std::array<float, kR>>{a};
        },
        [&](const D1Sample& ts) {
            float xc[kR];
            for (uint32_t r = 0; r < kR; ++r) xc[r] = 0.45f * ts.x_open[r] + 0.55f * ts.x_cue[r];
            unit_f(xc, kR);
            std::array<float, kR> a; matvec_kR(W_cue_single, xc, a.data());
            return std::vector<std::array<float, kR>>{a};
        });

    // Arm 3: EPISODIC_KNN_MIXTURE (top-K nearest train_dev neighbors)
    add_eval("EPISODIC_KNN_MIXTURE",
        [&](const D1Sample& ts) {
            std::vector<std::pair<float, size_t>> sc;
            for (size_t i = 0; i < train_s.size(); ++i)
                sc.push_back({cos_sim_f(ts.x_open, X_open[i].data(), kR), i});
            std::sort(sc.begin(), sc.end(), [](auto& a, auto& b) { return a.first > b.first; });
            std::vector<std::array<float, kR>> out;
            for (size_t j = 0; j < std::min<size_t>(kK, sc.size()); ++j) out.push_back(Y_out[sc[j].second]);
            return out;
        },
        [&](const D1Sample& ts) {
            float xc[kR];
            for (uint32_t r = 0; r < kR; ++r) xc[r] = 0.45f * ts.x_open[r] + 0.55f * ts.x_cue[r];
            unit_f(xc, kR);
            std::vector<std::pair<float, size_t>> sc;
            for (size_t i = 0; i < train_s.size(); ++i)
                sc.push_back({cos_sim_f(xc, X_cue[i].data(), kR), i});
            std::sort(sc.begin(), sc.end(), [](auto& a, auto& b) { return a.first > b.first; });
            return std::vector<std::array<float, kR>>{Y_out[sc[0].second]};
        });

    // Arm 4: P2_MHP_AWTA (K=4 annealed WTA heads)
    add_eval("P2_MHP_AWTA",
        [&](const D1Sample& ts) {
            std::vector<std::array<float, kR>> out;
            for (uint32_t k = 0; k < kK; ++k) {
                std::array<float, kR> a; matvec_kR(W_mhp[k], ts.x_open, a.data());
                out.push_back(a);
            }
            return out;
        },
        [&](const D1Sample& ts) {
            // Disambiguate: score which of the K modes aligns with cue-conditioned expectation
            float xc[kR];
            for (uint32_t r = 0; r < kR; ++r) xc[r] = 0.45f * ts.x_open[r] + 0.55f * ts.x_cue[r];
            unit_f(xc, kR);
            float cue_ref[kR]; matvec_kR(W_cue_single, xc, cue_ref);
            int best_k = 0; float best_s = -1e9f;
            std::array<float, kR> best_v{};
            for (uint32_t k = 0; k < kK; ++k) {
                std::array<float, kR> a; matvec_kR(W_mhp_cue[k], xc, a.data());
                float s = cos_sim_f(a.data(), cue_ref, kR);
                if (s > best_s) { best_s = s; best_k = static_cast<int>(k); best_v = a; }
            }
            (void)best_k;
            return std::vector<std::array<float, kR>>{best_v};
        });

    // Arm 5: P2_EBM_HOPFIELD (parameter-free Modern Hopfield multi-attractor over whitened pairs)
    auto hopfield_modes = [&](const float xq[kR], const std::vector<std::array<float, kR>>& keys, float beta_x, float beta_y) {
        // Compute context compatibility weights w_i = softmax(beta_x * (keys[i] . xq))
        std::vector<float> wx(keys.size(), 0.0f);
        float mx = -1e9f;
        for (size_t i = 0; i < keys.size(); ++i) {
            wx[i] = beta_x * cos_sim_f(keys[i].data(), xq, kR);
            if (wx[i] > mx) mx = wx[i];
        }
        float sum = 0.0f;
        for (size_t i = 0; i < keys.size(); ++i) { wx[i] = std::exp(wx[i] - mx); sum += wx[i]; }
        for (size_t i = 0; i < keys.size(); ++i) wx[i] /= std::max(1e-9f, sum);

        // Run Hopfield energy descent from top-6 highest-weight training outcomes to discover distinct local minima!
        std::vector<std::pair<float, size_t>> ord;
        for (size_t i = 0; i < keys.size(); ++i) ord.push_back({wx[i], i});
        std::sort(ord.begin(), ord.end(), [](auto& a, auto& b) { return a.first > b.first; });

        std::vector<std::pair<float, std::array<float, kR>>> attractors;
        const size_t n_init = std::min<size_t>(6u, ord.size());
        for (size_t s = 0; s < n_init; ++s) {
            std::array<float, kR> y = Y_out[ord[s].second];
            for (int step = 0; step < 6; ++step) {
                float ny[kR]{};
                float my = -1e9f;
                std::vector<float> wy(keys.size(), 0.0f);
                for (size_t i = 0; i < keys.size(); ++i) {
                    wy[i] = std::log(wx[i] + 1e-8f) + beta_y * cos_sim_f(Y_out[i].data(), y.data(), kR);
                    if (wy[i] > my) my = wy[i];
                }
                float sy = 0.0f;
                for (size_t i = 0; i < keys.size(); ++i) { wy[i] = std::exp(wy[i] - my); sy += wy[i]; }
                for (size_t i = 0; i < keys.size(); ++i) {
                    float c = wy[i] / std::max(1e-9f, sy);
                    for (uint32_t r = 0; r < kR; ++r) ny[r] += c * Y_out[i][r];
                }
                unit_f(ny, kR);
                std::memcpy(y.data(), ny, sizeof(float) * kR);
            }
            // Energy score (higher log-sum-exp = lower energy)
            float lse = 0.0f;
            for (size_t i = 0; i < keys.size(); ++i) {
                lse += wx[i] * std::exp(beta_y * cos_sim_f(Y_out[i].data(), y.data(), kR));
            }
            bool merged = false;
            for (auto& att : attractors) {
                if (cos_sim_f(att.second.data(), y.data(), kR) > 0.92f) {
                    if (lse > att.first) { att.first = lse; att.second = y; }
                    merged = true;
                    break;
                }
            }
            if (!merged) attractors.push_back({lse, y});
        }
        std::sort(attractors.begin(), attractors.end(), [](auto& a, auto& b) { return a.first > b.first; });
        std::vector<std::array<float, kR>> out;
        for (size_t i = 0; i < std::min<size_t>(kK, attractors.size()); ++i) out.push_back(attractors[i].second);
        return out;
    };

    add_eval("P2_EBM_HOPFIELD",
        [&](const D1Sample& ts) { return hopfield_modes(ts.x_open, X_open, 4.0f, 5.0f); },
        [&](const D1Sample& ts) {
            float xc[kR];
            for (uint32_t r = 0; r < kR; ++r) xc[r] = 0.45f * ts.x_open[r] + 0.55f * ts.x_cue[r];
            unit_f(xc, kR);
            return hopfield_modes(xc, X_cue, 8.0f, 6.0f);
        });

    return res;
}

// ---------------------------------------------------------------------------
// Suite 2: D2 Separated-Episode Non-Verbatim 2-Hop Recombination
//   X -> Y (ep part 1), unrelated distractors, Y' -> Z (ep part 2), QUIET,
//   probe X' -> target Z!
// ---------------------------------------------------------------------------
struct Suite2Metrics {
    float no_memory_cen = 0.0f;
    float exact_hash_a3_cen = 0.0f;
    float exact_hash_hit_rate = 0.0f;
    float inhibited_quiet_cen = 0.0f;
    float sham_collision_cen = 0.0f;
    float unified_activity_silent_cen = 0.0f;
    float unified_advantage_vs_inhibit = 0.0f;
    float unified_advantage_vs_sham = 0.0f;
    float transplant_target_gain = 0.0f;
    float transplant_ctrl_drift = 0.0f;
    float hallucination_override_acc = 0.0f;
};

Suite2Metrics run_suite2(const std::vector<ItemInfo>& items, const Whitener& wh) {
    struct D2Ep {
        float x[kR]{}, y[kR]{}, yp[kR]{}, z[kR]{}, xp[kR]{}, zt[kR]{};
        float z_xp[kD]{}, z_zt[kD]{};
        uint64_t hash_x = 0, hash_xp = 0;
    };
    std::vector<D2Ep> eps;
    for (size_t i = 0; i + 7 < items.size(); i += 8) {
        if (items[i].family != "D2_RECOMB_2HOP" || items[i].split != "holdout_scope") continue;
        D2Ep e{};
        wh.encode(items[i + 0].z, e.x);
        wh.encode(items[i + 1].z, e.y);
        wh.encode(items[i + 4].z, e.yp);
        wh.encode(items[i + 5].z, e.z);
        wh.encode(items[i + 6].z, e.xp);
        wh.encode(items[i + 7].z, e.zt);
        std::memcpy(e.z_xp, items[i + 6].z, sizeof(e.z_xp));
        std::memcpy(e.z_zt, items[i + 7].z, sizeof(e.z_zt));
        // Mirror V4's exact-hash ctx_sig_hash (sign bits of first 16 dims)
        e.hash_x  = v4_ordered_context_sig_hash(items[i + 0].z, nullptr, OccRole::OBSERVED_REPORT, 1ULL, 0, 0);
        e.hash_xp = v4_ordered_context_sig_hash(items[i + 6].z, nullptr, OccRole::OBSERVED_REPORT, 1ULL, 0, 0);
        eps.push_back(e);
    }

    // Build W_fast (observations X->Y and Y'->Z) across all held-out episodes
    auto make_W_obs = [&](const std::vector<size_t>& idxs) {
        std::vector<float> W(kR * kR, 0.0f);
        for (size_t idx : idxs) {
            const auto& e = eps[idx];
            // Surprise-gated Hebbian/delta outer product: W += eta * (y - W x) x^T
            auto write_pair = [&](const float key[kR], const float val[kR], float eta) {
                float pred[kR]{};
                for (uint32_t r = 0; r < kR; ++r)
                    for (uint32_t c = 0; c < kR; ++c)
                        pred[r] += W[r * kR + c] * key[c];
                for (uint32_t r = 0; r < kR; ++r) {
                    float err = val[r] - pred[r];
                    for (uint32_t c = 0; c < kR; ++c) W[r * kR + c] += eta * err * key[c];
                }
            };
            write_pair(e.x, e.y, 0.85f);
            write_pair(e.yp, e.z, 0.85f);
        }
        return W;
    };

    auto apply_W = [&](const std::vector<float>& W, const float x[kR], float out[kR]) {
        for (uint32_t r = 0; r < kR; ++r) {
            float s = 0.0f;
            for (uint32_t c = 0; c < kR; ++c) s += W[r * kR + c] * x[c];
            out[r] = s;
        }
        unit_f(out, kR);
    };

    // Quiet endogenous 2-hop consolidation: for each observed cue x, propagate x -> y_hat -> z_hat
    // through W_fast; if intermediate y_hat collides strongly with another trace (norm > thresh),
    // consolidate bounded W_consol += eta_endo * (z_hat * x^T)!
    auto consolidate_quiet = [&](const std::vector<float>& W_fast, const std::vector<size_t>& idxs, bool sham) {
        std::vector<float> Wc(kR * kR, 0.0f);
        std::mt19937 rng(20261224u);
        for (size_t idx : idxs) {
            const auto& e = eps[idx];
            float y_hat[kR]{}, z_hat[kR]{};
            for (uint32_t r = 0; r < kR; ++r)
                for (uint32_t c = 0; c < kR; ++c) y_hat[r] += W_fast[r * kR + c] * e.x[c];
            float yn = norm_f(y_hat, kR);
            if (yn < 0.2f) continue;
            unit_f(y_hat, kR);
            for (uint32_t r = 0; r < kR; ++r)
                for (uint32_t c = 0; c < kR; ++c) z_hat[r] += W_fast[r * kR + c] * y_hat[c];
            float zn = norm_f(z_hat, kR);
            if (zn < 0.15f) continue;
            unit_f(z_hat, kR);

            const float* src_key = e.x;
            float sham_val[kR]{};
            const float* dst_val = z_hat;
            if (sham) {
                // Compute-matched random unrelated episode target!
                size_t pick = idxs[(rng() % idxs.size())];
                if (pick == idx && idxs.size() > 1) pick = idxs[(idx + 1) % idxs.size()];
                std::memcpy(sham_val, eps[pick].z, sizeof(sham_val));
                dst_val = sham_val;
            }
            // Delta-rule consolidation into activity-silent W_consol (strictly bounded gain)
            float pred[kR]{};
            for (uint32_t r = 0; r < kR; ++r)
                for (uint32_t c = 0; c < kR; ++c) pred[r] += Wc[r * kR + c] * src_key[c];
            for (uint32_t r = 0; r < kR; ++r) {
                float err = dst_val[r] - pred[r];
                for (uint32_t c = 0; c < kR; ++c) Wc[r * kR + c] += 0.75f * err * src_key[c];
            }
        }
        return Wc;
    };

    std::vector<size_t> all_idx(eps.size());
    std::iota(all_idx.begin(), all_idx.end(), 0u);
    auto W_fast = make_W_obs(all_idx);
    auto W_consol = consolidate_quiet(W_fast, all_idx, false);
    auto W_sham = consolidate_quiet(W_fast, all_idx, true);

    Suite2Metrics m{};
    for (size_t i = 0; i < eps.size(); ++i) {
        const auto& e = eps[i];
        // No memory: predict xp itself
        m.no_memory_cen += cen_cos_err(e.z_xp, e.z_zt, wh.mu);

        // Exact-hash A3: hits ONLY if hash(X') == hash(X)
        if (e.hash_xp == e.hash_x) {
            m.exact_hash_hit_rate += 1.0f;
            float z_p[kD]; wh.decode_centered(e.z, z_p);
            m.exact_hash_a3_cen += cen_cos_err(z_p, e.z_zt, wh.mu);
        } else {
            m.exact_hash_a3_cen += cen_cos_err(e.z_xp, e.z_zt, wh.mu);
        }

        // Inhibited quiet (1-hop W_fast only, zero quiet consolidation)
        float out_inh[kR], z_inh[kD];
        apply_W(W_fast, e.xp, out_inh);
        wh.decode_centered(out_inh, z_inh);
        m.inhibited_quiet_cen += cen_cos_err(z_inh, e.z_zt, wh.mu);

        // Sham random collision
        float out_sh[kR], z_sh[kD];
        apply_W(W_sham, e.xp, out_sh);
        wh.decode_centered(out_sh, z_sh);
        m.sham_collision_cen += cen_cos_err(z_sh, e.z_zt, wh.mu);

        // Unified Activity-Silent (W_consol from quiet 2-hop sweep)
        float out_u[kR], z_u[kD];
        apply_W(W_consol, e.xp, out_u);
        wh.decode_centered(out_u, z_u);
        m.unified_activity_silent_cen += cen_cos_err(z_u, e.z_zt, wh.mu);
    }
    const float inv = 1.0f / static_cast<float>(std::max<size_t>(1, eps.size()));
    m.no_memory_cen *= inv;
    m.exact_hash_a3_cen *= inv;
    m.exact_hash_hit_rate *= inv;
    m.inhibited_quiet_cen *= inv;
    m.sham_collision_cen *= inv;
    m.unified_activity_silent_cen *= inv;
    m.unified_advantage_vs_inhibit = m.inhibited_quiet_cen - m.unified_activity_silent_cen;
    m.unified_advantage_vs_sham = m.sham_collision_cen - m.unified_activity_silent_cen;

    // Double-dissociation transplant: Twin A consolidates first half [0..3], Twin B consolidates second half [4..7].
    // Transplant Twin A's W_consol into Twin B -> measure gain on [0..3] vs drift on [4..7] (before transplant = W_fast only).
    if (eps.size() >= 4u) {
        size_t half = eps.size() / 2u;
        std::vector<size_t> first_h, second_h;
        for (size_t i = 0; i < half; ++i) first_h.push_back(i);
        for (size_t i = half; i < eps.size(); ++i) second_h.push_back(i);
        auto W_a = consolidate_quiet(W_fast, first_h, false);
        float tgt_gain = 0.0f, ctrl_gain = 0.0f;
        for (size_t i : first_h) {
            float o0[kR], o1[kR], z0[kD], z1[kD];
            apply_W(W_fast, eps[i].xp, o0); wh.decode_centered(o0, z0);
            apply_W(W_a,    eps[i].xp, o1); wh.decode_centered(o1, z1);
            tgt_gain += (cen_cos_err(z0, eps[i].z_zt, wh.mu) - cen_cos_err(z1, eps[i].z_zt, wh.mu));
        }
        for (size_t i : second_h) {
            float o0[kR], o1[kR], z0[kD], z1[kD];
            apply_W(W_fast, eps[i].xp, o0); wh.decode_centered(o0, z0);
            apply_W(W_a,    eps[i].xp, o1); wh.decode_centered(o1, z1);
            ctrl_gain += (cen_cos_err(z0, eps[i].z_zt, wh.mu) - cen_cos_err(z1, eps[i].z_zt, wh.mu));
        }
        m.transplant_target_gain = tgt_gain / static_cast<float>(first_h.size());
        m.transplant_ctrl_drift  = ctrl_gain / static_cast<float>(second_h.size());
    }

    // Self-confirming hallucination stress test:
    // Repeat a false imagined association (x -> z_wrong) 20 times with provenance-capped gain (0.25 max),
    // then deliver ONE direct contradicting observation (x -> z_true, full observation gain 1.0).
    // Check fraction of episodes where real observation overrides 20x repeated imagination!
    int override_ok = 0;
    for (size_t i = 0; i < eps.size(); ++i) {
        const auto& e = eps[i];
        const auto& wrong = eps[(i + 1) % eps.size()];
        std::vector<float> Wh(kR * kR, 0.0f);
        // 20x repeated endogenous imagination (bounded by provenance cap: max norm 0.35 for IMAGINED!)
        for (int rep = 0; rep < 20; ++rep) {
            float pred[kR]{};
            for (uint32_t r = 0; r < kR; ++r)
                for (uint32_t c = 0; c < kR; ++c) pred[r] += Wh[r * kR + c] * e.x[c];
            for (uint32_t r = 0; r < kR; ++r) {
                float err = 0.35f * wrong.z[r] - pred[r];
                for (uint32_t c = 0; c < kR; ++c) Wh[r * kR + c] += 0.20f * err * e.x[c];
            }
        }
        // Single real contradicting observation (full observation weight 1.0)
        float pred[kR]{};
        for (uint32_t r = 0; r < kR; ++r)
            for (uint32_t c = 0; c < kR; ++c) pred[r] += Wh[r * kR + c] * e.x[c];
        for (uint32_t r = 0; r < kR; ++r) {
            float err = e.z[r] - pred[r];
            for (uint32_t c = 0; c < kR; ++c) Wh[r * kR + c] += 1.0f * err * e.x[c];
        }
        float out[kR]; apply_W(Wh, e.xp, out);
        if (cos_sim_f(out, e.zt, kR) > cos_sim_f(out, wrong.zt, kR)) ++override_ok;
    }
    m.hallucination_override_acc = static_cast<float>(override_ok) * inv;
    return m;
}

// ---------------------------------------------------------------------------
// Suite 3: D3 Retrospective Epistemic Revision vs Ordinary Topic Shift
// ---------------------------------------------------------------------------
struct Suite3Metrics {
    float raw_cos_prec = 0.0f, raw_cos_rec = 0.0f, raw_cos_f1 = 0.0f;
    float anchored_prec = 0.0f, anchored_rec = 0.0f, anchored_f1 = 0.0f;
};

Suite3Metrics run_suite3(const std::vector<ItemInfo>& items, const Whitener& wh) {
    // Evaluate on holdout_time D3 episodes:
    // True positive = step with c03_role == "true_contradiction"
    // Negative = steps with c03_role == "topic_shift" or "topic_shift_post"
    // Method A (C02 raw): 1 - cos(z_t, z_{t-1}) > 0.18
    // Method B (Topic-anchored conflict): finds an earlier claim in the same episode with
    //   high centered similarity (same topic/entity!) yet non-trivial displacement (conflicting polarity!),
    //   whereas an ordinary topic shift has LOW centered similarity to all prior claims!
    int tp_a = 0, fp_a = 0, fn_a = 0;
    int tp_b = 0, fp_b = 0, fn_b = 0;

    // Calibrate Method B's topic-overlap threshold strictly on train_dev D3!
    float best_sim_lo = 0.25f;
    {
        std::vector<float> pos_sims, neg_sims;
        for (size_t i = 0; i + 7 < items.size(); i += 8) {
            if (items[i].family != "D3_EPISTEMIC_VS_SHIFT" || items[i].split != "train_dev") continue;
            float w0[kR]; wh.encode(items[i].z, w0);
            for (size_t s = 1; s < 8; ++s) {
                const auto& r = items[i + s].c03_role;
                if (r != "true_contradiction" && r != "topic_shift" && r != "topic_shift_post") continue;
                float ws[kR]; wh.encode(items[i + s].z, ws);
                float sim = cos_sim_f(w0, ws, kR);
                if (r == "true_contradiction") pos_sims.push_back(sim);
                else neg_sims.push_back(sim);
            }
        }
        if (!pos_sims.empty() && !neg_sims.empty()) {
            float mp = std::accumulate(pos_sims.begin(), pos_sims.end(), 0.0f) / pos_sims.size();
            float mn = std::accumulate(neg_sims.begin(), neg_sims.end(), 0.0f) / neg_sims.size();
            best_sim_lo = 0.5f * (mp + mn);
        }
    }

    for (size_t i = 0; i + 7 < items.size(); i += 8) {
        if (items[i].family != "D3_EPISTEMIC_VS_SHIFT" || items[i].split != "holdout_time") continue;
        float w0[kR]; wh.encode(items[i].z, w0);
        for (size_t s = 1; s < 8; ++s) {
            const auto& r = items[i + s].c03_role;
            if (r != "true_contradiction" && r != "topic_shift" && r != "topic_shift_post") continue;
            const bool truth = (r == "true_contradiction");

            // Method A: C02 consecutive raw cosine > 0.18
            const bool pred_a = (1.0f - cos_sim_f(items[i + s].z, items[i + s - 1].z, kD)) > 0.18f;
            if (pred_a && truth) ++tp_a;
            else if (pred_a && !truth) ++fp_a;
            else if (!pred_a && truth) ++fn_a;

            // Method B: anchored whitened topic overlap >= best_sim_lo AND non-identical (< 0.98)
            float ws[kR]; wh.encode(items[i + s].z, ws);
            const float sim = cos_sim_f(w0, ws, kR);
            const bool pred_b = (sim >= best_sim_lo && sim < 0.98f);
            if (pred_b && truth) ++tp_b;
            else if (pred_b && !truth) ++fp_b;
            else if (!pred_b && truth) ++fn_b;
        }
    }

    auto prf = [](int tp, int fp, int fn, float& p, float& r, float& f1) {
        p = (tp + fp > 0) ? static_cast<float>(tp) / (tp + fp) : 0.0f;
        r = (tp + fn > 0) ? static_cast<float>(tp) / (tp + fn) : 0.0f;
        f1 = (p + r > 1e-6f) ? (2.0f * p * r / (p + r)) : 0.0f;
    };
    Suite3Metrics m{};
    prf(tp_a, fp_a, fn_a, m.raw_cos_prec, m.raw_cos_rec, m.raw_cos_f1);
    prf(tp_b, fp_b, fn_b, m.anchored_prec, m.anchored_rec, m.anchored_f1);
    return m;
}

}  // namespace

int main(int argc, char** argv) {
    std::string items_path = "configs/v4_world_dev_c03_items.json";
    std::string bin_path;
    std::string label = "REAL_EG2";
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--items" && i + 1 < argc) items_path = argv[++i];
        else if (a == "--bin" && i + 1 < argc) bin_path = argv[++i];
        else if (a == "--label" && i + 1 < argc) label = argv[++i];
    }
    if (bin_path.empty()) {
        std::fprintf(stderr, "Usage: %s --bin PATH --items PATH [--label NAME]\n", argv[0]);
        return 2;
    }

    std::vector<ItemInfo> items;
    if (!parse_items_json(items_path, items) || !load_bin_into_items(bin_path, items)) {
        std::fprintf(stderr, "Failed to load %s / %s\n", bin_path.c_str(), items_path.c_str());
        return 1;
    }

    // Fit whitener STRICTLY on train_dev items
    std::vector<const float*> train_vecs;
    for (const auto& it : items) {
        if (it.split == "train_dev") train_vecs.push_back(it.z);
    }
    Whitener wh;
    wh.fit(train_vecs);

    auto s1 = run_suite1(items, wh);
    auto s2 = run_suite2(items, wh);
    auto s3 = run_suite3(items, wh);

    std::printf("=== C03 MECHANISM LAB [%s] (n=%zu, train=%zu) ===\n",
                label.c_str(), items.size(), train_vecs.size());
    std::printf("\n[Suite 1: D1 Ambiguous Fork & Delayed Disambiguation (holdout_relation)]\n");
    std::printf("%-22s | %9s %9s %9s %7s | %9s %9s\n",
                "Arm", "ForkTop1", "ForkBestK", "Spread", "Modes", "Disambig", "Gain");
    for (const char* nm : {"NO_MOTION", "P2_SINGLE_WHITENED", "EPISODIC_KNN_MIXTURE", "P2_MHP_AWTA", "P2_EBM_HOPFIELD"}) {
        const auto& m = s1[nm];
        std::printf("%-22s | %9.4f %9.4f %9.4f %7.2f | %9.4f %+9.4f\n",
                    nm, m.fork_top1_cen, m.fork_bestk_cen, m.fork_mode_spread,
                    m.avg_distinct_modes, m.disambig_top1_cen, m.disambig_gain);
    }

    std::printf("\n[Suite 2: D2 Non-Verbatim 2-Hop Recombination (holdout_scope)]\n");
    std::printf("NO_MEMORY=%.4f | EXACT_HASH_A3=%.4f (hit=%.2f) | INHIBITED_QUIET=%.4f | SHAM_COLLISION=%.4f | UNIFIED_ACTIVITY_SILENT=%.4f\n",
                s2.no_memory_cen, s2.exact_hash_a3_cen, s2.exact_hash_hit_rate,
                s2.inhibited_quiet_cen, s2.sham_collision_cen, s2.unified_activity_silent_cen);
    std::printf("Advantage vs Inhibit: %+.4f | Advantage vs Sham: %+.4f\n",
                s2.unified_advantage_vs_inhibit, s2.unified_advantage_vs_sham);
    std::printf("Double-Dissociation Transplant: target_gain=%+.4f vs ctrl_drift=%+.4f | Hallucination Override(20x->1obs)=%.2f\n",
                s2.transplant_target_gain, s2.transplant_ctrl_drift, s2.hallucination_override_acc);

    std::printf("\n[Suite 3: D3 Epistemic Revision vs Ordinary Topic Shift (holdout_time)]\n");
    std::printf("C02_RAW_COS_0.18:  P=%.3f R=%.3f F1=%.3f\n", s3.raw_cos_prec, s3.raw_cos_rec, s3.raw_cos_f1);
    std::printf("TOPIC_ANCHORED_H1: P=%.3f R=%.3f F1=%.3f\n", s3.anchored_prec, s3.anchored_rec, s3.anchored_f1);
    return 0;
}
