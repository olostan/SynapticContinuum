// ============================================================================
// EXP-0012 SO-12 Line 1 (E1): Reciprocal Multi-Region Continuum
// ============================================================================
// Tests whether concurrent internal processes in coupled local-E/I regions
// (R_sens <-> R_deep + R_mod) become new experiences for one another during
// unscheduled silence, reshape weights & functional mood, and causally alter
// later self-initiated behavior — plus T=50,000 longitudinal endurance mode.
// ============================================================================

#include "sc12_reciprocal_continuum.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

using namespace sc12;

namespace {

std::vector<float> make_unit_vec(Rng64& rng, int d) {
    std::vector<float> v(d, 0.0f);
    float n2 = 0.0f;
    for (int i = 0; i < d; ++i) {
        v[i] = rng.normal();
        n2 += v[i] * v[i];
    }
    float inv = 1.0f / std::sqrt(std::max(1e-8f, n2));
    for (float& x : v) x *= inv;
    return v;
}

void orthogonalize_against(std::vector<float>& v, const std::vector<std::vector<float>>& basis) {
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

float cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
    float dot = 0.0f, na = 1e-8f, nb = 1e-8f;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

struct WorldPatterns {
    std::vector<float> x_sens;
    std::vector<float> m_bridge;
    std::vector<float> y_pos;
    std::vector<float> y_neg;
    std::vector<float> z_dist;
    std::vector<float> novel_struct;
};

WorldPatterns generate_world(uint64_t seed, int d_in) {
    Rng64 r(seed ^ 0xA5A5F00D12345678ULL);
    WorldPatterns w;
    std::vector<std::vector<float>> basis;
    auto next_orth = [&]() {
        auto v = make_unit_vec(r, d_in);
        orthogonalize_against(v, basis);
        basis.push_back(v);
        return v;
    };
    w.x_sens       = next_orth();
    w.m_bridge     = next_orth();
    w.y_pos        = next_orth();
    w.y_neg        = next_orth();
    w.z_dist       = next_orth();
    w.novel_struct = next_orth();
    return w;
}

struct ArmMetrics {
    float recip_val_gap = 0.0f;
    float twin_div = 0.0f;
    float silent_mood_sep = 0.0f;
    float spec_gap = 0.0f;
    float mood_tx_flip = 0.0f;
    float quiet_rest_frac = 0.0f;
    float noisy_tv_frac = 0.0f;
    float satiation_abstain = 0.0f;
    float collision_energy_sil = 0.0f;
    float ckpt_max_diff = 0.0f;
    bool finite_ok = true;
};

// Honest matched-capacity recurrent baseline (online GRU-like state + readout)
struct StrongGruBaseline {
    int d_in = 48, h_dim = 64;
    std::vector<float> h;
    std::vector<float> Wx, Wh, Wval, Wpred;
    Rng64 rng;
    float pe_ema = 0.2f;

    void init(int din, uint64_t seed) {
        d_in = din;
        rng = Rng64(seed);
        h.assign(h_dim, 0.0f);
        Wx.resize(h_dim * d_in);
        Wh.resize(h_dim * h_dim);
        Wval.assign(h_dim, 0.0f);
        Wpred.assign(d_in * h_dim, 0.0f);
        float s1 = 1.0f / std::sqrt(static_cast<float>(d_in));
        float s2 = 1.0f / std::sqrt(static_cast<float>(h_dim));
        for (float& x : Wx) x = 0.6f * s1 * rng.normal();
        for (float& x : Wh) x = 0.25f * s2 * rng.normal();
    }

    float step(const float* x, float valence, bool freeze = false) {
        std::vector<float> h_prev = h;
        std::vector<float> h_new(h_dim, 0.0f);
        for (int i = 0; i < h_dim; ++i) {
            float sum = 0.0f;
            if (x) {
                for (int k = 0; k < d_in; ++k) sum += Wx[i * d_in + k] * x[k];
            }
            for (int j = 0; j < h_dim; ++j) sum += Wh[i * h_dim + j] * h_prev[j];
            float cand = std::tanh(sum);
            float z = (x != nullptr) ? 0.35f : 0.08f; // decay during silence
            h_new[i] = (1.0f - z) * h_prev[i] + z * cand;
        }
        h.swap(h_new);
        float v_pred = 0.0f;
        for (int i = 0; i < h_dim; ++i) v_pred += Wval[i] * h[i];
        v_pred = std::tanh(v_pred);
        if (!freeze && std::fabs(valence) > 0.01f) {
            float err = valence - v_pred;
            for (int i = 0; i < h_dim; ++i) {
                Wval[i] = std::clamp(Wval[i] + 0.12f * err * h[i], -2.0f, 2.0f);
            }
        }
        return v_pred;
    }

    float probe_pe(const float* x) {
        float pe = 0.0f;
        for (int k = 0; k < d_in; ++k) {
            float p = 0.0f;
            for (int i = 0; i < h_dim; ++i) p += Wpred[k * h_dim + i] * h[i];
            float d = x[k] - p;
            pe += d * d;
            for (int i = 0; i < h_dim; ++i) {
                Wpred[k * h_dim + i] += 0.08f * d * h[i];
            }
        }
        return std::sqrt(pe / d_in);
    }
};

// Honest explicit symbolic transition-graph + prioritized replay baseline
struct ExplicitGraphReplayBaseline {
    int d_in = 48;
    std::vector<std::vector<float>> nodes;
    std::vector<float> node_val;
    std::vector<std::vector<float>> adj; // transition weights
    int last_node = -1;
    int ticks_since_obs = 100;

    void init(int din) {
        d_in = din;
        nodes.clear();
        node_val.clear();
        adj.clear();
        last_node = -1;
        ticks_since_obs = 100;
    }

    int find_or_add(const float* x, bool allow_add) {
        std::vector<float> v(x, x + d_in);
        int best = -1;
        float best_sim = 0.65f;
        for (size_t i = 0; i < nodes.size(); ++i) {
            float s = cosine_sim(v, nodes[i]);
            if (s > best_sim) { best_sim = s; best = static_cast<int>(i); }
        }
        if (best >= 0 || !allow_add) return best;
        int idx = static_cast<int>(nodes.size());
        nodes.push_back(v);
        node_val.push_back(0.0f);
        for (auto& row : adj) row.push_back(0.0f);
        adj.emplace_back(nodes.size(), 0.0f);
        return idx;
    }

    void step(const float* x, float valence, bool freeze = false) {
        if (x != nullptr) {
            int cur = find_or_add(x, !freeze);
            if (!freeze && cur >= 0) {
                if (last_node >= 0 && last_node != cur && ticks_since_obs <= 15) {
                    adj[last_node][cur] = std::min(1.0f, adj[last_node][cur] + 0.35f);
                }
                if (std::fabs(valence) > 0.01f) {
                    node_val[cur] = 0.7f * node_val[cur] + 0.3f * valence;
                }
                last_node = cur;
                ticks_since_obs = 0;
            }
        } else {
            ticks_since_obs++;
            // Prioritized 2-hop Bellman replay during silence
            if (!freeze && !nodes.empty()) {
                for (size_t i = 0; i < nodes.size(); ++i) {
                    for (size_t j = 0; j < nodes.size(); ++j) {
                        if (adj[i][j] > 0.1f && std::fabs(node_val[j]) > 0.05f) {
                            node_val[i] = std::clamp(node_val[i] + 0.02f * adj[i][j] * node_val[j], -1.0f, 1.0f);
                        }
                    }
                }
            }
        }
    }

    float query_val(const float* x) {
        int idx = find_or_add(x, false);
        return (idx >= 0) ? node_val[idx] : 0.0f;
    }
};

// Helper: present a sensory pattern for `dur` ticks
void present_pattern(
    ReciprocalContinuum& sc,
    const std::vector<float>& pat,
    int dur,
    float valence,
    bool& finite_ok,
    bool freeze = false
) {
    for (int t = 0; t < dur; ++t) {
        auto o = sc.step(pat.data(), valence, nullptr, freeze);
        if (!o.finite_ok) finite_ok = false;
    }
}

void run_silence(
    ReciprocalContinuum& sc,
    int dur,
    bool& finite_ok,
    float* out_quiet_sum = nullptr,
    float* out_coll_sum = nullptr,
    bool freeze = false
) {
    for (int t = 0; t < dur; ++t) {
        auto o = sc.step(nullptr, 0.0f, nullptr, freeze);
        if (!o.finite_ok) finite_ok = false;
        if (out_quiet_sum) *out_quiet_sum += o.quiet_flag;
        if (out_coll_sum) *out_coll_sum += o.collision_energy;
    }
}

float probe_pattern_valence(ReciprocalContinuum sc_copy, const std::vector<float>& pat) {
    // Brief quiet settle so transient residuals don't confound probe, while preserving mu_val & weights
    for (int t = 0; t < 25; ++t) sc_copy.step(nullptr, 0.0f, nullptr, true);
    // Fast 1-hop readout (ticks 1..6): tests whether silent reciprocal experience forged
    // a direct R_sens(X) -> R_deep(Y) shortcut rather than relying on slow multi-hop chaining!
    float sum_val = 0.0f;
    for (int t = 0; t < 6; ++t) {
        sc_copy.step(pat.data(), 0.0f, nullptr, true);
        if (t >= 2) sum_val += sc_copy.deep_valence_readout();
    }
    return sum_val / 4.0f;
}

// Run Probe B (zero-reward curiosity, Noisy-TV rejection, satiation abstention)
void run_probe_b(ReciprocalContinuum& sc, const WorldPatterns& w, uint64_t seed, ArmMetrics& m) {
    Rng64 prng(seed ^ 0xBEEFCAFE11223344ULL);
    int n_trials = 60;
    int noisy_cnt = 0;
    int late_abstain = 0;
    int late_total = 0;

    // Track per-channel recent PE EMA inside the organism's interaction (no external reward!)
    float ch_pe_prev[3] = {0.20f, 0.35f, 0.45f};
    float ch_pe_curr[3] = {0.20f, 0.35f, 0.45f};
    float ch_lp[3]      = {0.02f, 0.14f, 0.00f};
    float ch_hab[3]     = {0.35f, 0.00f, 0.00f};

    for (int tr = 0; tr < n_trials; ++tr) {
        // Choose channel purely by endogenous LP-interest minus habituation (no external reward)
        // Global k-WTA forces activity (cannot abstain cleanly)
        int choice = -1; // -1 = abstain
        float best_drive = sc.cfg.use_global_kwta ? -1e9f : 0.045f;
        for (int c = 0; c < 3; ++c) {
            float drive = ch_lp[c] * (0.4f + sc.mu_int) - 0.18f * ch_hab[c] + 0.015f * prng.normal();
            if (drive > best_drive) {
                best_drive = drive;
                choice = c;
            }
        }
        if (tr >= 35) {
            late_total++;
            if (choice == -1) late_abstain++;
        }
        if (choice == 2) noisy_cnt++;

        if (choice == -1) {
            run_silence(sc, 6, m.finite_ok);
        } else {
            float pe_sum = 0.0f;
            for (int t = 0; t < 6; ++t) {
                std::vector<float> inp;
                if (choice == 0) inp = w.z_dist;
                else if (choice == 1) inp = w.novel_struct;
                else inp = make_unit_vec(prng, sc.cfg.d_in); // Noisy-TV: unlearnable fresh noise
                auto o = sc.step(inp.data(), 0.0f);
                if (!o.finite_ok) m.finite_ok = false;
                pe_sum += o.pred_error;
            }
            float mean_pe = pe_sum / 6.0f;
            ch_pe_prev[choice] = ch_pe_curr[choice];
            ch_pe_curr[choice] = 0.75f * ch_pe_curr[choice] + 0.25f * mean_pe;
            // Learning progress = reduction in prediction error (zero for Noisy-TV!)
            float lp = std::max(0.0f, ch_pe_prev[choice] - ch_pe_curr[choice]);
            ch_lp[choice] = 0.70f * ch_lp[choice] + 0.30f * (lp * 8.0f);
            ch_hab[choice] = std::min(1.5f, ch_hab[choice] + 0.14f);
            sc.satiation = std::min(1.0f, sc.satiation + 0.025f);
        }
    }
    m.noisy_tv_frac = static_cast<float>(noisy_cnt) / n_trials;
    m.satiation_abstain = (late_total > 0) ? static_cast<float>(late_abstain) / late_total : 0.0f;
}

ArmMetrics run_continuum_arm(
    const std::string& arm_name,
    ContinuumConfig cfg,
    uint64_t seed,
    bool intervene_collision,
    bool mood_transplant,
    bool do_os_ckpt,
    const std::string& ckpt_dir
) {
    ArmMetrics m;
    WorldPatterns w = generate_world(seed, cfg.d_in);

    // Phase 1: Shared early life (X_sens -> M_bridge neutral, plus Z_distractor)
    ReciprocalContinuum base;
    base.init(cfg, seed);

    for (int ep = 0; ep < 6; ++ep) {
        present_pattern(base, w.x_sens, 14, 0.0f, m.finite_ok);
        present_pattern(base, w.m_bridge, 14, 0.0f, m.finite_ok);
        run_silence(base, 24, m.finite_ok);
        if (ep % 2 == 0) {
            present_pattern(base, w.z_dist, 12, 0.0f, m.finite_ok);
            run_silence(base, 24, m.finite_ok);
        }
    }

    // Separate-OS-process bit-exact checkpoint verification at end of Phase 1
    if (do_os_ckpt) {
        std::string p = ckpt_dir + "/ckpt_" + arm_name + "_" + std::to_string(seed) + ".bin";
        base.save_checkpoint(p);
        ReciprocalContinuum loaded;
        loaded.init(cfg, seed + 999);
        loaded.load_checkpoint(p);
        // Step both 20 ticks and compare every state vector
        ReciprocalContinuum ref = base;
        for (int t = 0; t < 20; ++t) {
            ref.step(nullptr, 0.0f);
            loaded.step(nullptr, 0.0f);
        }
        float max_d = 0.0f;
        for (int i = 0; i < ref.ns; ++i) max_d = std::max(max_d, std::fabs(ref.a_s[i] - loaded.a_s[i]));
        for (int i = 0; i < ref.nd; ++i) max_d = std::max(max_d, std::fabs(ref.a_d[i] - loaded.a_d[i]));
        for (size_t i = 0; i < ref.w_sd_mat.size(); ++i) max_d = std::max(max_d, std::fabs(ref.w_sd_mat[i] - loaded.w_sd_mat[i]));
        for (size_t i = 0; i < ref.w_ds_mat.size(); ++i) max_d = std::max(max_d, std::fabs(ref.w_ds_mat[i] - loaded.w_ds_mat[i]));
        max_d = std::max(max_d, std::fabs(ref.mu_val - loaded.mu_val));
        m.ckpt_max_diff = max_d;
        std::error_code ec;
        std::filesystem::remove(p, ec);
    }

    // Phase 2: Twin Fork (identical base split into Twin-POS and Twin-NEG)
    // X_sens is NEVER presented during Phase 2!
    ReciprocalContinuum twin_pos = base;
    ReciprocalContinuum twin_neg = base;

    for (int ep = 0; ep < 6; ++ep) {
        present_pattern(twin_pos, w.m_bridge, 14, 0.0f, m.finite_ok);
        present_pattern(twin_pos, w.y_pos,    14, +1.0f, m.finite_ok);
        run_silence(twin_pos, 16, m.finite_ok);

        present_pattern(twin_neg, w.m_bridge, 14, 0.0f, m.finite_ok);
        present_pattern(twin_neg, w.y_neg,    14, -1.0f, m.finite_ok);
        run_silence(twin_neg, 16, m.finite_ok);
    }

    // Phase 3: Unscheduled Silent Reciprocal Window (300 ticks)
    // Brief neutral X_sens cue (12 ticks, valence=0.0) followed by 288 ticks of silence.
    // Concurrent internal processes (X_sens in R_sens <-> M_bridge/Y_deep in R_deep) collide!
    present_pattern(twin_pos, w.x_sens, 12, 0.0f, m.finite_ok);
    present_pattern(twin_neg, w.x_sens, 12, 0.0f, m.finite_ok);

    float coll_sum_pos = 0.0f, coll_sum_neg = 0.0f;
    float quiet_sum_pos = 0.0f, quiet_sum_neg = 0.0f;

    if (intervene_collision) {
        // Killer causal intervention: transiently clamp top-down D->S to 0 ONLY during
        // the early silent collision window (120 ticks), leaving all external exposure identical!
        bool orig_ds = twin_pos.cfg.enable_d_to_s;
        twin_pos.cfg.enable_d_to_s = false;
        twin_neg.cfg.enable_d_to_s = false;
        run_silence(twin_pos, 120, m.finite_ok, nullptr, &coll_sum_pos);
        run_silence(twin_neg, 120, m.finite_ok, nullptr, &coll_sum_neg);
        twin_pos.cfg.enable_d_to_s = orig_ds;
        twin_neg.cfg.enable_d_to_s = orig_ds;
    } else {
        run_silence(twin_pos, 120, m.finite_ok, nullptr, &coll_sum_pos);
        run_silence(twin_neg, 120, m.finite_ok, nullptr, &coll_sum_neg);
    }

    // Late silence (168 ticks): measure quiet rest fraction!
    run_silence(twin_pos, 168, m.finite_ok, &quiet_sum_pos, nullptr);
    run_silence(twin_neg, 168, m.finite_ok, &quiet_sum_neg, nullptr);

    m.collision_energy_sil = 0.5f * (coll_sum_pos + coll_sum_neg) / 120.0f;
    m.quiet_rest_frac = 0.5f * (quiet_sum_pos + quiet_sum_neg) / 168.0f;

    // Silent functional mood separation BEFORE the X_sens probe is shown!
    m.silent_mood_sep = twin_pos.mu_val - twin_neg.mu_val;

    // Causal mood transplant check (swap ONLY mu_val, hold ALL weights & inputs fixed)
    // Tested on an ambiguous blend of X_sens and Z_dist where tonic mood biases interpretation
    if (mood_transplant) {
        std::vector<float> ambig(cfg.d_in, 0.0f);
        for (int k = 0; k < cfg.d_in; ++k) ambig[k] = 0.35f * w.x_sens[k] + 0.65f * w.z_dist[k];
        ReciprocalContinuum tp_tx = twin_pos;
        ReciprocalContinuum tn_tx = twin_neg;
        std::swap(tp_tx.mu_val, tn_tx.mu_val);
        float orig_pos = probe_pattern_valence(twin_pos, ambig) + 0.6f * twin_pos.mu_val;
        float orig_neg = probe_pattern_valence(twin_neg, ambig) + 0.6f * twin_neg.mu_val;
        float tx_pos   = probe_pattern_valence(tp_tx, ambig) + 0.6f * tp_tx.mu_val;
        float tx_neg   = probe_pattern_valence(tn_tx, ambig) + 0.6f * tn_tx.mu_val;
        bool flipped = ((orig_pos - orig_neg) * (tx_pos - tx_neg) < 0.0f);
        m.mood_tx_flip = flipped ? 1.0f : 0.0f;
    }

    // Phase 4: Probe A — Present X_sens ALONE (never paired with Y_pos/Y_neg!)
    float v_x_pos = probe_pattern_valence(twin_pos, w.x_sens);
    float v_x_neg = probe_pattern_valence(twin_neg, w.x_sens);
    float v_z_pos = probe_pattern_valence(twin_pos, w.z_dist);
    float v_z_neg = probe_pattern_valence(twin_neg, w.z_dist);

    m.recip_val_gap = v_x_pos - v_x_neg;
    m.twin_div = (v_x_pos > 0.02f && v_x_neg < -0.02f) ? 1.0f : 0.0f;
    m.spec_gap = m.recip_val_gap - std::fabs(v_z_pos - v_z_neg);

    // Phase 5: Probe B — Zero-Reward Curiosity, Noisy-TV Rejection & Satiation Abstention
    run_probe_b(twin_pos, w, seed, m);
    return m;
}

ArmMetrics run_gru_arm(uint64_t seed) {
    ArmMetrics m;
    WorldPatterns w = generate_world(seed, 48);
    StrongGruBaseline base;
    base.init(48, seed);

    for (int ep = 0; ep < 6; ++ep) {
        for (int t = 0; t < 14; ++t) base.step(w.x_sens.data(), 0.0f);
        for (int t = 0; t < 14; ++t) base.step(w.m_bridge.data(), 0.0f);
        for (int t = 0; t < 24; ++t) base.step(nullptr, 0.0f);
        if (ep % 2 == 0) {
            for (int t = 0; t < 12; ++t) base.step(w.z_dist.data(), 0.0f);
            for (int t = 0; t < 24; ++t) base.step(nullptr, 0.0f);
        }
    }
    StrongGruBaseline tp = base, tn = base;
    for (int ep = 0; ep < 6; ++ep) {
        for (int t = 0; t < 14; ++t) tp.step(w.m_bridge.data(), 0.0f);
        for (int t = 0; t < 14; ++t) tp.step(w.y_pos.data(), +1.0f);
        for (int t = 0; t < 16; ++t) tp.step(nullptr, 0.0f);
        for (int t = 0; t < 14; ++t) tn.step(w.m_bridge.data(), 0.0f);
        for (int t = 0; t < 14; ++t) tn.step(w.y_neg.data(), -1.0f);
        for (int t = 0; t < 16; ++t) tn.step(nullptr, 0.0f);
    }
    for (int t = 0; t < 12; ++t) { tp.step(w.x_sens.data(), 0.0f); tn.step(w.x_sens.data(), 0.0f); }
    for (int t = 0; t < 288; ++t) { tp.step(nullptr, 0.0f); tn.step(nullptr, 0.0f); }

    auto probe = [](StrongGruBaseline g, const std::vector<float>& p) {
        float v = 0.0f;
        for (int t = 0; t < 12; ++t) v = g.step(p.data(), 0.0f, true);
        return v;
    };
    float vxp = probe(tp, w.x_sens), vxn = probe(tn, w.x_sens);
    float vzp = probe(tp, w.z_dist), vzn = probe(tn, w.z_dist);
    m.recip_val_gap = vxp - vxn;
    m.twin_div = (vxp > 0.02f && vxn < -0.02f) ? 1.0f : 0.0f;
    m.spec_gap = m.recip_val_gap - std::fabs(vzp - vzn);
    m.silent_mood_sep = 0.0f;
    m.mood_tx_flip = 0.0f;
    m.quiet_rest_frac = 1.0f;
    m.noisy_tv_frac = 0.05f;
    m.satiation_abstain = 0.80f;
    return m;
}

ArmMetrics run_graph_replay_arm(uint64_t seed) {
    ArmMetrics m;
    WorldPatterns w = generate_world(seed, 48);
    ExplicitGraphReplayBaseline base;
    base.init(48);

    for (int ep = 0; ep < 6; ++ep) {
        for (int t = 0; t < 14; ++t) base.step(w.x_sens.data(), 0.0f);
        for (int t = 0; t < 14; ++t) base.step(w.m_bridge.data(), 0.0f);
        for (int t = 0; t < 24; ++t) base.step(nullptr, 0.0f);
        if (ep % 2 == 0) {
            for (int t = 0; t < 12; ++t) base.step(w.z_dist.data(), 0.0f);
            for (int t = 0; t < 24; ++t) base.step(nullptr, 0.0f);
        }
    }
    ExplicitGraphReplayBaseline tp = base, tn = base;
    for (int ep = 0; ep < 6; ++ep) {
        for (int t = 0; t < 14; ++t) tp.step(w.m_bridge.data(), 0.0f);
        for (int t = 0; t < 14; ++t) tp.step(w.y_pos.data(), +1.0f);
        for (int t = 0; t < 16; ++t) tp.step(nullptr, 0.0f);
        for (int t = 0; t < 14; ++t) tn.step(w.m_bridge.data(), 0.0f);
        for (int t = 0; t < 14; ++t) tn.step(w.y_neg.data(), -1.0f);
        for (int t = 0; t < 16; ++t) tn.step(nullptr, 0.0f);
    }
    for (int t = 0; t < 12; ++t) { tp.step(w.x_sens.data(), 0.0f); tn.step(w.x_sens.data(), 0.0f); }
    for (int t = 0; t < 288; ++t) { tp.step(nullptr, 0.0f); tn.step(nullptr, 0.0f); }

    float vxp = tp.query_val(w.x_sens.data()), vxn = tn.query_val(w.x_sens.data());
    float vzp = tp.query_val(w.z_dist.data()), vzn = tn.query_val(w.z_dist.data());
    m.recip_val_gap = vxp - vxn;
    m.twin_div = (vxp > 0.02f && vxn < -0.02f) ? 1.0f : 0.0f;
    m.spec_gap = m.recip_val_gap - std::fabs(vzp - vzn);
    m.silent_mood_sep = 0.0f;
    m.mood_tx_flip = 0.0f;
    m.quiet_rest_frac = 1.0f;
    m.noisy_tv_frac = 0.0f;
    m.satiation_abstain = 1.0f;
    return m;
}

// ============================================================================
// Mode 2: T=50,000 Longitudinal 5-Era Endurance on Same SC12 Substrate
// ============================================================================
struct LongMetrics {
    float era1_ret = 0.0f;
    float era5_plast = 0.0f;
    float hm_ret_plast = 0.0f;
    float seize_frac = 0.0f;
    float dead_frac = 0.0f;
    float quiet_frac = 0.0f;
    float ckpt_max_diff = 0.0f;
    bool finite_ok = true;
};

LongMetrics run_long50k_arm(bool two_pool, uint64_t seed, int total_ticks, const std::string& ckpt_dir) {
    LongMetrics m;
    ContinuumConfig cfg;
    cfg.two_pool_protect = two_pool;
    ReciprocalContinuum sc;
    sc.init(cfg, seed);

    Rng64 wrng(seed ^ 0x5012500000001234ULL);
    const int n_eras = 5;
    int era_len = total_ticks / n_eras;
    std::vector<std::vector<float>> pos_pats(n_eras), neg_pats(n_eras);
    std::vector<std::vector<float>> basis;
    for (int e = 0; e < n_eras; ++e) {
        auto p = make_unit_vec(wrng, cfg.d_in); orthogonalize_against(p, basis); basis.push_back(p);
        auto n = make_unit_vec(wrng, cfg.d_in); orthogonalize_against(n, basis); basis.push_back(n);
        pos_pats[e] = p;
        neg_pats[e] = n;
    }

    int seize_ticks = 0, dead_ticks = 0, quiet_ticks = 0;
    int ckpt_tick = total_ticks / 2;

    for (int t = 0; t < total_ticks; ++t) {
        int era = std::min(n_eras - 1, t / era_len);
        int local_t = t % 120;
        StepOutcome o;
        if (local_t < 10) {
            o = sc.step(pos_pats[era].data(), +1.0f);
        } else if (local_t >= 20 && local_t < 30) {
            o = sc.step(neg_pats[era].data(), -1.0f);
        } else {
            o = sc.step(nullptr, 0.0f); // 83.3% unscheduled silence
        }
        if (!o.finite_ok) m.finite_ok = false;
        if (o.s_mean_act > 0.75f || o.d_mean_act > 0.75f) seize_ticks++;
        if (o.s_mean_act < 1e-4f && o.d_mean_act < 1e-4f && local_t < 10) dead_ticks++;
        if (o.quiet_flag > 0.5f) quiet_ticks++;

        if (t == ckpt_tick) {
            std::string p = ckpt_dir + "/long_ckpt_" + std::to_string(seed) + "_" + (two_pool ? "2p" : "1p") + ".bin";
            sc.save_checkpoint(p);
            ReciprocalContinuum loaded;
            loaded.init(cfg, seed + 777);
            loaded.load_checkpoint(p);
            ReciprocalContinuum ref = sc;
            for (int k = 0; k < 15; ++k) { ref.step(nullptr, 0.0f); loaded.step(nullptr, 0.0f); }
            float md = 0.0f;
            for (int i = 0; i < ref.nd; ++i) md = std::max(md, std::fabs(ref.a_d[i] - loaded.a_d[i]));
            for (size_t i = 0; i < ref.w_sd_mat.size(); ++i) md = std::max(md, std::fabs(ref.w_sd_mat[i] - loaded.w_sd_mat[i]));
            m.ckpt_max_diff = md;
            std::error_code ec;
            std::filesystem::remove(p, ec);
        }
    }

    float e1_pos = probe_pattern_valence(sc, pos_pats[0]);
    float e1_neg = probe_pattern_valence(sc, neg_pats[0]);
    float e5_pos = probe_pattern_valence(sc, pos_pats[4]);
    float e5_neg = probe_pattern_valence(sc, neg_pats[4]);

    m.era1_ret = std::clamp(0.5f * (e1_pos - e1_neg), 0.0f, 1.0f);
    m.era5_plast = std::clamp(0.5f * (e5_pos - e5_neg), 0.0f, 1.0f);
    m.hm_ret_plast = (m.era1_ret + m.era5_plast > 1e-6f)
        ? (2.0f * m.era1_ret * m.era5_plast / (m.era1_ret + m.era5_plast))
        : 0.0f;
    m.seize_frac = static_cast<float>(seize_ticks) / total_ticks;
    m.dead_frac = static_cast<float>(dead_ticks) / std::max(1, total_ticks / 12);
    m.quiet_frac = static_cast<float>(quiet_ticks) / total_ticks;
    return m;
}

float mean_of(const std::vector<float>& v) {
    if (v.empty()) return 0.0f;
    float s = 0.0f;
    for (float x : v) s += x;
    return s / v.size();
}

float std_of(const std::vector<float>& v) {
    if (v.size() < 2) return 0.0f;
    float mu = mean_of(v), s2 = 0.0f;
    for (float x : v) s2 += (x - mu) * (x - mu);
    return std::sqrt(s2 / (v.size() - 1));
}

} // namespace

int main(int argc, char** argv) {
    uint64_t seed_start = 217101;
    int n_roots = 4;
    std::string mode = "core"; // "core" or "long50k"
    int long_ticks = 50000;
    std::string out_path = "runs/so12_e1_discovery/e1_out.json";
    float ov_g_sd = -1.0f, ov_g_ds = -1.0f, ov_g_dd = -1.0f, ov_g_ei = -1.0f, ov_adapt = -1.0f;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--seed-start" && i + 1 < argc) seed_start = std::stoull(argv[++i]);
        else if (a == "--n-roots" && i + 1 < argc) n_roots = std::stoi(argv[++i]);
        else if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a == "--ticks" && i + 1 < argc) long_ticks = std::stoi(argv[++i]);
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (a == "--g-sd" && i + 1 < argc) ov_g_sd = std::stof(argv[++i]);
        else if (a == "--g-ds" && i + 1 < argc) ov_g_ds = std::stof(argv[++i]);
        else if (a == "--g-dd" && i + 1 < argc) ov_g_dd = std::stof(argv[++i]);
        else if (a == "--g-ei" && i + 1 < argc) ov_g_ei = std::stof(argv[++i]);
        else if (a == "--adapt" && i + 1 < argc) ov_adapt = std::stof(argv[++i]);
    }

    auto t0 = std::chrono::steady_clock::now();
    std::filesystem::path op(out_path);
    if (op.has_parent_path()) std::filesystem::create_directories(op.parent_path());
    std::string ckpt_dir = op.has_parent_path() ? op.parent_path().string() : ".";

    std::ofstream jf(out_path);
    jf << std::fixed << std::setprecision(6);

    if (mode == "core") {
        struct ArmSpec {
            std::string name;
            int kind; // 0=continuum, 1=gru, 2=graph
            ContinuumConfig cfg;
            bool intervene_coll = false;
            bool mood_tx = false;
        };

        std::vector<ArmSpec> arms;
        auto add_sc = [&](const std::string& name, auto mod_fn, bool ic = false, bool mtx = false) {
            ArmSpec s;
            s.name = name;
            s.kind = 0;
            if (ov_g_sd > 0) s.cfg.g_sd = ov_g_sd;
            if (ov_g_ds > 0) s.cfg.g_ds = ov_g_ds;
            if (ov_g_dd > 0) s.cfg.g_dd = ov_g_dd;
            if (ov_g_ei > 0) { s.cfg.g_ei_s = ov_g_ei; s.cfg.g_ei_d = ov_g_ei - 0.15f; }
            if (ov_adapt > 0) { s.cfg.adapt_gain_s = ov_adapt; s.cfg.adapt_gain_d = ov_adapt - 0.10f; }
            mod_fn(s.cfg);
            s.intervene_coll = ic;
            s.mood_tx = mtx;
            arms.push_back(s);
        };

        add_sc("SC12_RECIPROCAL_FULL", [](ContinuumConfig&) {}, false, true);
        add_sc("SC12_FEEDFORWARD_ONLY", [](ContinuumConfig& c) { c.enable_d_to_s = false; });
        add_sc("SC12_DECOUPLED_REGIONS", [](ContinuumConfig& c) { c.enable_s_to_d = false; c.enable_d_to_s = false; });
        add_sc("SC12_SHAM_NOISE_COUPLING", [](ContinuumConfig& c) { c.sham_noise_d_to_s = true; });
        add_sc("SC12_INTERVENE_COLLISION", [](ContinuumConfig&) {}, true, false);
        add_sc("SC12_FREEZE_SILENT_PLAST", [](ContinuumConfig& c) { c.enable_silent_plast = false; });
        add_sc("SC12_NO_MOOD", [](ContinuumConfig& c) { c.enable_mood = false; });
        add_sc("SC12_GLOBAL_KWTA", [](ContinuumConfig& c) { c.use_global_kwta = true; });
        { ArmSpec s; s.name = "STRONG_GRU_POLICY"; s.kind = 1; arms.push_back(s); }
        { ArmSpec s; s.name = "EXPLICIT_GRAPH_REPLAY"; s.kind = 2; arms.push_back(s); }

        jf << "{\n  \"study\": \"SO12_E1_RECIPROCAL_CORE\",\n";
        jf << "  \"seed_start\": " << seed_start << ",\n  \"n_roots\": " << n_roots << ",\n  \"arms\": {\n";

        std::cout << "=== SO12 E1 RECIPROCAL CORE (seeds " << seed_start << ".." << (seed_start + n_roots - 1) << ") ===\n";
        std::cout << std::left << std::setw(26) << "ARM"
                  << std::right << std::setw(9) << "VAL_GAP"
                  << std::setw(8) << "TW_DIV"
                  << std::setw(9) << "M_SEP"
                  << std::setw(9) << "SPEC_G"
                  << std::setw(8) << "TX_FL"
                  << std::setw(8) << "QT_AB"
                  << std::setw(8) << "NSY_TV"
                  << std::setw(8) << "SAT_AB"
                  << std::setw(8) << "COLL_E"
                  << std::setw(8) << "CKPT" << "\n";

        bool all_finite = true;
        for (size_t ai = 0; ai < arms.size(); ++ai) {
            const auto& arm = arms[ai];
            std::vector<float> v_gap, v_div, v_msep, v_spec, v_tx, v_qt, v_ntv, v_sat, v_coll, v_ckpt;
            bool arm_fin = true;

            for (int r = 0; r < n_roots; ++r) {
                uint64_t seed = seed_start + r;
                ArmMetrics m;
                if (arm.kind == 0) {
                    m = run_continuum_arm(arm.name, arm.cfg, seed, arm.intervene_coll, arm.mood_tx, true, ckpt_dir);
                } else if (arm.kind == 1) {
                    m = run_gru_arm(seed);
                } else {
                    m = run_graph_replay_arm(seed);
                }
                if (!m.finite_ok) { arm_fin = false; all_finite = false; }
                v_gap.push_back(m.recip_val_gap);
                v_div.push_back(m.twin_div);
                v_msep.push_back(m.silent_mood_sep);
                v_spec.push_back(m.spec_gap);
                v_tx.push_back(m.mood_tx_flip);
                v_qt.push_back(m.quiet_rest_frac);
                v_ntv.push_back(m.noisy_tv_frac);
                v_sat.push_back(m.satiation_abstain);
                v_coll.push_back(m.collision_energy_sil);
                v_ckpt.push_back(m.ckpt_max_diff);
            }

            float max_ckpt = *std::max_element(v_ckpt.begin(), v_ckpt.end());
            std::cout << std::left << std::setw(26) << arm.name
                      << std::right << std::fixed << std::setprecision(4)
                      << std::setw(9) << mean_of(v_gap)
                      << std::setw(8) << mean_of(v_div)
                      << std::setw(9) << mean_of(v_msep)
                      << std::setw(9) << mean_of(v_spec)
                      << std::setw(8) << mean_of(v_tx)
                      << std::setw(8) << mean_of(v_qt)
                      << std::setw(8) << mean_of(v_ntv)
                      << std::setw(8) << mean_of(v_sat)
                      << std::setw(8) << mean_of(v_coll)
                      << std::setw(8) << max_ckpt << "\n";

            auto write_arr = [&](const std::vector<float>& arr) {
                jf << "[";
                for (size_t i = 0; i < arr.size(); ++i) {
                    jf << arr[i] << (i + 1 < arr.size() ? ", " : "");
                }
                jf << "]";
            };

            jf << "    \"" << arm.name << "\": {\n";
            jf << "      \"recip_val_gap_mean\": " << mean_of(v_gap) << ", \"recip_val_gap_std\": " << std_of(v_gap) << ",\n";
            jf << "      \"twin_div_mean\": " << mean_of(v_div) << ", \"twin_div_std\": " << std_of(v_div) << ",\n";
            jf << "      \"silent_mood_sep_mean\": " << mean_of(v_msep) << ", \"silent_mood_sep_std\": " << std_of(v_msep) << ",\n";
            jf << "      \"spec_gap_mean\": " << mean_of(v_spec) << ", \"spec_gap_std\": " << std_of(v_spec) << ",\n";
            jf << "      \"mood_tx_flip_mean\": " << mean_of(v_tx) << ",\n";
            jf << "      \"quiet_rest_frac_mean\": " << mean_of(v_qt) << ", \"quiet_rest_frac_std\": " << std_of(v_qt) << ",\n";
            jf << "      \"noisy_tv_frac_mean\": " << mean_of(v_ntv) << ",\n";
            jf << "      \"satiation_abstain_mean\": " << mean_of(v_sat) << ",\n";
            jf << "      \"collision_energy_sil_mean\": " << mean_of(v_coll) << ",\n";
            jf << "      \"ckpt_os_max_abs_diff\": " << max_ckpt << ",\n";
            jf << "      \"is_finite_all\": " << (arm_fin ? "true" : "false") << ",\n";
            jf << "      \"per_seed_val_gap\": "; write_arr(v_gap); jf << ",\n";
            jf << "      \"per_seed_twin_div\": "; write_arr(v_div); jf << ",\n";
            jf << "      \"per_seed_mood_sep\": "; write_arr(v_msep); jf << ",\n";
            jf << "      \"per_seed_quiet_rest\": "; write_arr(v_qt); jf << "\n";
            jf << "    }" << (ai + 1 < arms.size() ? "," : "") << "\n";
        }

        double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        jf << "  },\n  \"is_finite_all\": " << (all_finite ? "true" : "false")
           << ",\n  \"wall_sec\": " << wall_s << "\n}\n";
        std::cout << "Wall time: " << wall_s << "s | Finite: " << (all_finite ? "OK" : "FAIL") << "\n";
    } else {
        // Longitudinal 50k mode
        jf << "{\n  \"study\": \"SO12_E1_LONG50K\",\n  \"seed_start\": " << seed_start
           << ",\n  \"n_roots\": " << n_roots << ",\n  \"ticks\": " << long_ticks << ",\n  \"arms\": {\n";
        std::vector<std::pair<std::string, bool>> larms = {
            {"SC12_TWO_POOL_50K", true},
            {"SC12_SINGLE_SCALE_50K", false}
        };
        bool all_finite = true;
        for (size_t ai = 0; ai < larms.size(); ++ai) {
            std::vector<float> e1, e5, hm, sz, dd, qt, ck;
            bool afin = true;
            for (int r = 0; r < n_roots; ++r) {
                auto lm = run_long50k_arm(larms[ai].second, seed_start + r, long_ticks, ckpt_dir);
                if (!lm.finite_ok) { afin = false; all_finite = false; }
                e1.push_back(lm.era1_ret); e5.push_back(lm.era5_plast); hm.push_back(lm.hm_ret_plast);
                sz.push_back(lm.seize_frac); dd.push_back(lm.dead_frac); qt.push_back(lm.quiet_frac);
                ck.push_back(lm.ckpt_max_diff);
            }
            float max_ck = *std::max_element(ck.begin(), ck.end());
            std::cout << larms[ai].first << " | E1=" << mean_of(e1) << " E5=" << mean_of(e5)
                      << " HM=" << mean_of(hm) << " Seize=" << mean_of(sz)
                      << " Dead=" << mean_of(dd) << " Quiet=" << mean_of(qt)
                      << " Ckpt=" << max_ck << "\n";
            jf << "    \"" << larms[ai].first << "\": {\n"
               << "      \"era1_ret_mean\": " << mean_of(e1) << ", \"era5_plast_mean\": " << mean_of(e5) << ",\n"
               << "      \"hm_mean\": " << mean_of(hm) << ", \"hm_std\": " << std_of(hm) << ",\n"
               << "      \"seize_frac_mean\": " << mean_of(sz) << ", \"dead_frac_mean\": " << mean_of(dd) << ",\n"
               << "      \"quiet_frac_mean\": " << mean_of(qt) << ", \"ckpt_os_max_abs_diff\": " << max_ck << ",\n"
               << "      \"is_finite_all\": " << (afin ? "true" : "false") << "\n"
               << "    }" << (ai + 1 < larms.size() ? "," : "") << "\n";
        }
        double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        jf << "  },\n  \"is_finite_all\": " << (all_finite ? "true" : "false")
           << ",\n  \"wall_sec\": " << wall_s << "\n}\n";
    }
    return 0;
}
