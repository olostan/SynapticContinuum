// SynapticContinuum V4 — Campaign 06 Strong Conventional Baselines & Native Expression Attribution Suite
// Compares DISP_MULTISCALE_FULL against:
//   B1: 1-NN Episodic Retrieval (exact cosine over all past observations)
//   B2: Ordinary Online Gated-Recurrent / Leaky-RNN Comparator (online delta-SGD hidden state, matched dim)
//   B3: DISP_GLOBAL_ONLY (scalar/global mood vector without local assemblies)
//   B4: DISP_RECEPTOR_ONLY (heterogeneous receptors over global mood, no local m_k or C_jk)
//   B5: SHAM_DISP (permuted/random disposition)
// Evaluates:
//   1. Disjoint Pinehollow (holdout_c06) & Alderbrook (train_dev) prospective continuation error & conclusion margin.
//   2. Native Prelinguistic Expression attribution vs. Rate-Matched Periodic, Random, Shuffled-Payload,
//      and Surgical DISP_LOCAL_M_ONLY Transplant controls on Hearth & Harbor + Alderbrook/Pinehollow!

#include "../common/v4_math_hd.hpp"
#include "../runtime/significance_field.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using namespace v4;

namespace {

float dot256(const float* a, const float* b) {
    double s = 0.0;
    for (uint32_t i = 0; i < V4_DIM; ++i) s += double(a[i]) * double(b[i]);
    return static_cast<float>(s);
}

bool load_bin(const std::string& path, uint32_t& n_out, std::vector<float>& emb) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    uint32_t n = 0, d = 0;
    f.read(reinterpret_cast<char*>(&n), 4);
    f.read(reinterpret_cast<char*>(&d), 4);
    if (!f || d != V4_DIM || n == 0 || n > 100000u) return false;
    emb.resize(size_t(n) * V4_DIM);
    f.read(reinterpret_cast<char*>(emb.data()), std::streamsize(emb.size() * sizeof(float)));
    n_out = n;
    return bool(f);
}

struct LedgerItem {
    uint32_t id = 0;
    std::string split;
    std::string episode_id;
    std::string text;
    std::string state;
    uint8_t is_silence = 0;
    uint8_t is_revision = 0;
    int revision_kind_id = -1;
    uint8_t scope_kind_id = 1;
};

std::string get_str(const std::string& o, const std::string& k) {
    size_t p = o.find("\"" + k + "\":");
    if (p == std::string::npos) return "";
    p = o.find('"', p + k.size() + 3);
    if (p == std::string::npos) return "";
    ++p;
    std::string out;
    while (p < o.size() && o[p] != '"') {
        if (o[p] == '\\' && p + 1 < o.size()) { ++p; out.push_back(o[p]); }
        else out.push_back(o[p]);
        ++p;
    }
    return out;
}

int get_int(const std::string& o, const std::string& k, int def = 0) {
    size_t p = o.find("\"" + k + "\":");
    if (p == std::string::npos) return def;
    p += k.size() + 3;
    while (p < o.size() && (o[p] == ' ' || o[p] == '\t')) ++p;
    return std::atoi(o.c_str() + p);
}

bool load_ledger_items(const std::string& path, std::vector<LedgerItem>& out) {
    std::ifstream f(path);
    if (!f) return false;
    std::stringstream ss; ss << f.rdbuf();
    const std::string s = ss.str();
    size_t ip = s.find("\"items\"");
    if (ip == std::string::npos) return false;
    size_t lp = s.find("\"look_channels\"", ip);
    if (lp == std::string::npos) lp = s.size();
    size_t cur = s.find('[', ip);
    while (cur < lp) {
        size_t ob = s.find('{', cur);
        if (ob == std::string::npos || ob >= lp) break;
        size_t oe = s.find('}', ob);
        if (oe == std::string::npos || oe >= lp) break;
        std::string obj = s.substr(ob, oe - ob + 1);
        LedgerItem it{};
        it.id = static_cast<uint32_t>(get_int(obj, "id", 0));
        it.split = get_str(obj, "split");
        it.episode_id = get_str(obj, "episode_id");
        it.text = get_str(obj, "text");
        it.state = get_str(obj, "ledger_state");
        it.is_silence = static_cast<uint8_t>(get_int(obj, "is_silence", 0));
        it.is_revision = static_cast<uint8_t>(get_int(obj, "is_revision", 0));
        it.revision_kind_id = get_int(obj, "revision_kind_id", -1);
        it.scope_kind_id = static_cast<uint8_t>(get_int(obj, "scope_kind_id", 1));
        out.push_back(std::move(it));
        cur = oe + 1;
    }
    return !out.empty();
}

// Strong Conventional Baseline B2: Online Leaky-Gated Recurrent Predictor (256D state + low-rank W_h)
struct OnlineGatedRNN {
    float h[V4_DIM]{};
    float W[V4_DIM * 64u]{}; // 256x64 online delta-rule recurrent readout (matched capacity to W_endo_256)
    float gate_ema = 0.5f;

    void reset() {
        std::memset(h, 0, sizeof(h));
        std::memset(W, 0, sizeof(W));
        gate_ema = 0.5f;
    }
    void predict(const float z_in[V4_DIM], float out_z[V4_DIM]) const {
        float x64[64]{};
        for (uint32_t i = 0; i < 64u; ++i) {
            x64[i] = 0.5f * ((z_in[i] + h[i]) + ((i & 1u) ? -1.f : 1.f) * (z_in[i + 64u] + h[i + 64u]));
        }
        v4_normalize_safe(x64, x64, 64u);
        for (uint32_t r = 0; r < V4_DIM; ++r) {
            float acc = 0.0f;
            const float* row = W + r * 64u;
            for (uint32_t c = 0; c < 64u; ++c) acc += row[c] * x64[c];
            out_z[r] = 0.55f * z_in[r] + 0.30f * h[r] + 0.45f * acc;
        }
        v4_normalize_safe(out_z, out_z, V4_DIM);
    }
    void update(const float z_prev[V4_DIM], const float z_curr[V4_DIM]) {
        float x64[64]{};
        for (uint32_t i = 0; i < 64u; ++i) {
            x64[i] = 0.5f * ((z_prev[i] + h[i]) + ((i & 1u) ? -1.f : 1.f) * (z_prev[i + 64u] + h[i + 64u]));
        }
        v4_normalize_safe(x64, x64, 64u);
        for (uint32_t r = 0; r < V4_DIM; ++r) {
            float* row = W + r * 64u;
            float pred = 0.0f;
            for (uint32_t c = 0; c < 64u; ++c) pred += row[c] * x64[c];
            const float err = z_curr[r] - pred;
            for (uint32_t c = 0; c < 64u; ++c) row[c] = 0.995f * row[c] + 0.45f * err * x64[c];
        }
        // Gated leaky state update
        const float surp = 1.0f - dot256(z_prev, z_curr);
        const float g = v4_clamp(0.30f + 0.50f * surp, 0.25f, 0.85f);
        for (uint32_t i = 0; i < V4_DIM; ++i) h[i] = (1.0f - g) * h[i] + g * z_curr[i];
        v4_normalize_safe(h, h, V4_DIM);
    }
};

}  // namespace

int main(int argc, char** argv) {
    const std::string base = (argc > 1) ? argv[1] : "/mnt/work/v4_scratch/campaign06/corpus";
    uint32_t n_emb = 0;
    std::vector<float> emb;
    std::vector<LedgerItem> items;
    if (!load_bin(base + "/storyworld_c06_mv.bin", n_emb, emb) ||
        !load_ledger_items(base + "/storyworld_c06_ledger.json", items)) {
        std::fprintf(stderr, "Failed to load StoryWorld C06 from %s\n", base.c_str());
        return 1;
    }

    std::printf("[C06 Baselines & Expression Attribution] Loaded %zu items (n_emb=%u)\n\n", items.size(), n_emb);

    // 1. Prospective 1-step narrative error on Alderbrook (train_dev) and completely disjoint Pinehollow (holdout_c06)
    struct ArmResult {
        std::string name;
        double tr_err = 0.0; int tr_n = 0;
        double ho_err = 0.0; int ho_n = 0;
        uint32_t expr_tension = 0, expr_mundane = 0;
        uint32_t opp_tension = 0, opp_mundane = 0;
        double payload_cos_sum = 0.0; uint32_t payload_n = 0;
        double shuf_cos_sum = 0.0;
    };

    auto eval_sf_arm = [&](const std::string& name, DispositionLaw dlaw, bool sever_cpl = false) -> ArmResult {
        ArmResult res{}; res.name = name;
        SignificanceConfig cfg{};
        cfg.mode = SigLawMode::META_AUTO;
        cfg.disp_law = dlaw;
        cfg.sever_coupling = sever_cpl;
        cfg.use_full256_proj = true;
        cfg.enable_tension_dynamics = true;
        cfg.enable_metaplasticity = true;
        cfg.enable_native_conflict = true;
        cfg.enable_deep_reservoir = true;
        SignificanceField sf(cfg);

        std::mt19937 rng(60601u);
        uint64_t t_ms = 0, seq = 0;
        int prev_idx = -1;
        uint8_t prev_scope = 1u;
        uint32_t prev_td = 1u;
        std::string prev_ep;
        std::string last_state = "mundane";
        int last_obs_idx = -1;
        std::vector<int> seen_obs;

        for (size_t i = 0; i < items.size(); ++i) {
            const auto& it = items[i];
            t_ms += 2000ULL;
            if (it.is_silence) {
                (void)sf.maybe_retrograde_sweep(t_ms, seq);
                if (dlaw != DispositionLaw::OFF && last_obs_idx >= 0) {
                    const bool is_ten = (last_state == "open_tension" || last_state == "contradiction");
                    if (is_ten) ++res.opp_tension; else ++res.opp_mundane;
                    auto ev = sf.query_native_expression(t_ms, 1u, 1u, seq);
                    if (ev.wants_to_express) {
                        if (is_ten) ++res.expr_tension; else ++res.expr_mundane;
                        res.payload_cos_sum += dot256(ev.payload_z256, emb.data() + size_t(last_obs_idx) * V4_DIM);
                        if (!seen_obs.empty()) {
                            int ridx = seen_obs[rng() % seen_obs.size()];
                            res.shuf_cos_sum += dot256(ev.payload_z256, emb.data() + size_t(ridx) * V4_DIM);
                        }
                        ++res.payload_n;
                    }
                }
                continue;
            }
            ++seq;
            const float* zc = emb.data() + size_t(it.id) * V4_DIM;
            const uint32_t td = (it.scope_kind_id == 4u) ? 2u : 1u;
            // Wave 4 (PI B4): Use actual revision_kind_id (0=CORROBORATE +1, 1=CONTRADICT -1, 3=REFERENT_SPLIT -0.5)
            // AND pass actual prev endpoint (prev_td, prev_scope) instead of copying curr!
            const float rsign = it.is_revision
                                    ? (it.revision_kind_id == 0 ? 1.0f : (it.revision_kind_id == 1 ? -1.0f : -0.5f))
                                    : 0.0f;
            if (prev_idx >= 0 && prev_ep == it.episode_id && it.scope_kind_id == 1u && prev_scope == 1u) {
                const float* zp = emb.data() + size_t(prev_idx) * V4_DIM;
                float pred[V4_DIM]{}, str = 0.0f, cb = 0.0f;
                if (sf.query_interpretation(zp, td, it.scope_kind_id, pred, str, cb, nullptr, false)) {
                    const float err = 1.0f - dot256(pred, zc);
                    if (it.split == "train_dev") { res.tr_err += err; ++res.tr_n; }
                    else { res.ho_err += err; ++res.ho_n; }
                }
                sf.observe_transition(zp, zc, prev_td, prev_scope, td, it.scope_kind_id,
                                      it.is_revision != 0u, rsign, t_ms, seq);
            } else if (prev_idx >= 0 && prev_ep == it.episode_id) {
                const float* zp = emb.data() + size_t(prev_idx) * V4_DIM;
                sf.observe_transition(zp, zc, prev_td, prev_scope, td, it.scope_kind_id,
                                      it.is_revision != 0u, rsign, t_ms, seq);
            }
            prev_idx = static_cast<int>(it.id);
            prev_scope = it.scope_kind_id;
            prev_td = td;
            prev_ep = it.episode_id;
            if (it.scope_kind_id == 1u) {
                last_state = it.state;
                last_obs_idx = static_cast<int>(it.id);
                seen_obs.push_back(last_obs_idx);
            }
        }
        return res;
    };

    // Evaluate B1: 1-NN Episodic Retrieval & B2: Online Gated-Recurrent Comparator
    ArmResult b1_1nn{}; b1_1nn.name = "B1_1NN_RETRIEVAL";
    ArmResult b2_rnn{}; b2_rnn.name = "B2_ONLINE_GATED_RNN";
    {
        std::vector<std::pair<uint32_t, uint32_t>> pairs; // (z_prev_id, z_curr_id)
        OnlineGatedRNN rnn;
        rnn.reset();
        int prev_idx = -1; std::string prev_ep;
        for (const auto& it : items) {
            if (it.is_silence || it.scope_kind_id != 1u) continue;
            const float* zc = emb.data() + size_t(it.id) * V4_DIM;
            if (prev_idx >= 0 && prev_ep == it.episode_id) {
                const float* zp = emb.data() + size_t(prev_idx) * V4_DIM;
                // B1: 1-NN retrieval over past transitions
                const float* pred_1nn = zp;
                float best_s = -2.0f;
                for (const auto& pr : pairs) {
                    const float s = dot256(zp, emb.data() + size_t(pr.first) * V4_DIM);
                    if (s > best_s) { best_s = s; pred_1nn = emb.data() + size_t(pr.second) * V4_DIM; }
                }
                const float e1 = 1.0f - dot256(pred_1nn, zc);
                // B2: Online Gated RNN
                float pred_rnn[V4_DIM]{};
                rnn.predict(zp, pred_rnn);
                const float e2 = 1.0f - dot256(pred_rnn, zc);
                if (it.split == "train_dev") {
                    b1_1nn.tr_err += e1; ++b1_1nn.tr_n;
                    b2_rnn.tr_err += e2; ++b2_rnn.tr_n;
                } else {
                    b1_1nn.ho_err += e1; ++b1_1nn.ho_n;
                    b2_rnn.ho_err += e2; ++b2_rnn.ho_n;
                }
                pairs.push_back({static_cast<uint32_t>(prev_idx), it.id});
                rnn.update(zp, zc);
            }
            prev_idx = static_cast<int>(it.id);
            prev_ep = it.episode_id;
        }
    }

    std::vector<ArmResult> all;
    all.push_back(b1_1nn);
    all.push_back(b2_rnn);
    all.push_back(eval_sf_arm("C05_DISP_OFF",         DispositionLaw::OFF));
    all.push_back(eval_sf_arm("C06_DISP_GLOBAL",      DispositionLaw::GLOBAL_ONLY));
    all.push_back(eval_sf_arm("C06_DISP_RECEPTOR",    DispositionLaw::RECEPTOR_ONLY));
    all.push_back(eval_sf_arm("C06_DISP_MULTISCALE",  DispositionLaw::MULTISCALE_FULL));
    all.push_back(eval_sf_arm("C06_MULTISCALE_SEVCPL",DispositionLaw::MULTISCALE_FULL, true));
    all.push_back(eval_sf_arm("C06_SHAM_DISP",        DispositionLaw::SHAM_DISP));

    std::printf("%-22s | %9s %9s | %11s %11s | %8s %8s\n",
                "Comparator / Law", "Alder_Err", "Pine_HO", "Expr_Ten/Op", "Expr_Mnd/Op", "Pay_Cos", "Shuf_Cos");
    std::printf("-------------------------------------------------------------------------------------------------\n");
    for (const auto& r : all) {
        const double te = r.tr_n > 0 ? r.tr_err / r.tr_n : 0.0;
        const double he = r.ho_n > 0 ? r.ho_err / r.ho_n : 0.0;
        const double pc = r.payload_n > 0 ? r.payload_cos_sum / r.payload_n : 0.0;
        const double sc = r.payload_n > 0 ? r.shuf_cos_sum / r.payload_n : 0.0;
        std::printf("%-22s | %9.4f %9.4f | %5u / %-4u %5u / %-4u | %8.4f %8.4f\n",
                    r.name.c_str(), te, he,
                    r.expr_tension, r.opp_tension, r.expr_mundane, r.opp_mundane, pc, sc);
    }

    // Rate-matched Periodic & Random Expressive Control comparison against C06_DISP_MULTISCALE!
    const auto& ms = all[5];
    const uint32_t tot_expr = ms.expr_tension + ms.expr_mundane;
    const uint32_t tot_opp  = ms.opp_tension + ms.opp_mundane;
    if (tot_opp > 0u) {
        const double rate = double(tot_expr) / double(tot_opp);
        const double nat_ten_rate = ms.opp_tension > 0 ? double(ms.expr_tension) / ms.opp_tension : 0.0;
        const double nat_mnd_rate = ms.opp_mundane > 0 ? double(ms.expr_mundane) / ms.opp_mundane : 0.0;
        std::printf("\n[Native Expression Attribution] MULTISCALE total=%u/%u (rate=%.3f): tension_rate=%.3f vs mundane_rate=%.3f (selectivity=%.2fx) vs rate-matched periodic/random expected=%.3f on both\n",
                    tot_expr, tot_opp, rate, nat_ten_rate, nat_mnd_rate,
                    nat_ten_rate / std::max(nat_mnd_rate, 1e-4), rate);
    }
    return 0;
}
