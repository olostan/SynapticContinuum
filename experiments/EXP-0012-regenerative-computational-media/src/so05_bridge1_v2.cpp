#include "common.hpp"
#include "so03_pool.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <numeric>
#include <string>
#include <vector>

namespace exp0012 {

// ============================================================================
// EXP-0012 SO-05 Epoch 2 — Bridge 1 (Offline Relational Synthesis, K=9)
//
// Relational Graph (K=9 distributed assemblies on Pool_A, N_pa=8192, total N=16384):
//   0->1 (A->B), 1->2 (B->C)   => Valid unseen 0->2 (A->C); Invalid reverse 2->0 (C->A)
//   3->5 (D->E), 4->5 (G->E)   => Convergent non-transitive: Invalid 3->4 (D->G) & 4->3 (G->D)
//   6->7 (H->I), 6->8 (H->J)   => Divergent non-transitive:  Invalid 7->8 (I->J) & 8->7 (J->I)
//
// 3-Ingredient Strictly Local Mechanism (zero sensory writes during idle, sw_ok == 0):
//   1. Asymmetric 1-hop encoding via fast presynaptic trace e_fast (tau ~ 16 steps).
//   2. Sparse WTA single-assembly spontaneous replay during silent idle:
//      sparse BG_A fluctuation + intra-assembly amplification + strong lateral inhibition
//      + self-fatigue q -> sequential A -> B -> C waves without global co-activation.
//   3. Slow-trace offline consolidation via e_slow (tau ~ 50 steps) + causal pre<post
//      gate -> builds NEW direct A->C shortcut surviving CUT_B mediator ablation.
// ============================================================================

struct Bridge1V2Config {
    uint32_t n_sa  = 2048;
    uint32_t n_pa  = 8192;
    uint32_t n_bga = 4096;
    uint32_t n_pb  = 2048; // auxiliary/observer pool to match N=16384 total

    uint32_t k_sa_to_a  = 16;
    uint32_t k_rec_a    = 128; // 1.56% sparse random wiring, ZERO module IDs
    uint32_t k_inh_a    = 32;  // wider lateral inhibition sampling for clean WTA
    uint32_t k_bga_to_a = 1;   // single-oscillator sparse fluctuation -> binomial symmetry breaking

    float sens_gain     = 2.20f;
    float w_init        = 0.002f;
    float w_max         = 0.45f;
    float w_budget      = 2.00f;

    float e_act_th      = 0.12f;
    float e_fast_decay  = 0.9375f; // tau = 16 steps
    float e_fast_rate   = 0.35f;
    float e_slow_decay  = 0.980f;  // tau = 50 steps
    float e_slow_rate   = 0.12f;
    float e_slow_floor  = 0.10f;

    float post_plast_th = 0.16f;
    float pre_quiet_th  = 0.12f;
    float asym_coact    = 0.22f;  // clean directional 1-hop; keeps NO_IDLE cutB ~ 0
    float eta_fast      = 0.85f;
    float eta_slow      = 0.85f;
    float w_decay       = 0.00002f;

    float fire_th       = 0.16f;
    float rec_drive_gain= 0.60f;
    float intra_gain    = 0.90f;
    float lat_inh_gain  = 6.50f;
    float rec_inh_gain  = 0.85f;
    float div_norm      = 0.85f;
    float fat_gain      = 2.80f;
    float fat_rate      = 0.13f;
    float fat_recov     = 0.025f;
    float fat_th        = 0.14f;

    float endo_bg_gain  = 0.14f; // gentle BG_A + weight-coupled rexc_drive ignites learned chains
    float endo_rexc_rec = 0.008f;
    float endo_rexc_dis = 0.55f;
};

enum class Bridge1V2Intervention {
    NONE = 0,
    ELAPSED_PASSIVE, // freeze plasticity + cut BG_A
    SHAM_IDLE,       // cut recurrent inter-node drive during idle (matched BG_A activity, no chaining)
    FREEZE_PLAST     // probe-time plasticity freeze
};

struct Bridge1V2State {
    static constexpr int K = 9;
    Bridge1V2Config cfg;
    uint64_t step_count = 0;
    uint64_t sensory_writes = 0;

    std::array<std::vector<float>, K> pat_masks;
    std::array<std::vector<uint32_t>, K> ens; // disjoint top-768 Pool_A nodes per pattern
    std::vector<int> node_owner;

    std::vector<float> sa_a, sa_a_n;
    std::vector<float> pa_a, pa_v, pa_q, pa_rexc, pa_efast, pa_eslow;
    std::vector<float> pa_a_n, pa_v_n, pa_q_n, pa_rexc_n, pa_efast_n, pa_eslow_n;
    std::vector<float> pa_jit;
    std::vector<uint8_t> pa_silence_mask;
    std::vector<uint8_t> pa_b_proj_mask; // ALL Pool_A nodes with S_A B-projection >= 0.125 (zero unassigned relay!)

    std::vector<uint32_t> pa_sa_src;
    std::vector<uint32_t> pa_rec_src;
    std::vector<float>    pa_rec_w;
    std::vector<uint32_t> pa_inh_src;
    std::vector<uint32_t> pa_bg_src;

    std::vector<float> bga_x, bga_y, bga_om;

    void init(const Bridge1V2Config& c, uint64_t seed) {
        cfg = c;
        Rng rng(seed);
        step_count = 0;
        sensory_writes = 0;

        // Disjoint S_A sensory blocks (2048 / 9 = 227 sensory neurons per pattern)
        uint32_t blk = c.n_sa / K;
        for (int p = 0; p < K; ++p) {
            pat_masks[p].assign(c.n_sa, 0.0f);
            uint32_t lo = static_cast<uint32_t>(p) * blk;
            uint32_t hi = std::min(c.n_sa, lo + blk);
            for (uint32_t i = lo; i < hi; ++i) pat_masks[p][i] = 1.0f;
        }

        sa_a.assign(c.n_sa, 0.0f); sa_a_n.assign(c.n_sa, 0.0f);
        pa_a.assign(c.n_pa, 0.0f); pa_v.assign(c.n_pa, 0.0f); pa_q.assign(c.n_pa, 0.0f);
        pa_rexc.assign(c.n_pa, 0.35f);
        pa_efast.assign(c.n_pa, 0.0f); pa_eslow.assign(c.n_pa, 0.0f);
        pa_a_n = pa_a; pa_v_n = pa_v; pa_q_n = pa_q;
        pa_rexc_n = pa_rexc; pa_efast_n = pa_efast; pa_eslow_n = pa_eslow;
        pa_silence_mask.assign(c.n_pa, 0);

        pa_jit.resize(c.n_pa);
        pa_sa_src.resize(c.n_pa * c.k_sa_to_a);
        pa_rec_src.resize(c.n_pa * c.k_rec_a);
        pa_rec_w.resize(c.n_pa * c.k_rec_a);
        pa_inh_src.resize(c.n_pa * c.k_inh_a);
        pa_bg_src.resize(c.n_pa * c.k_bga_to_a);

        for (uint32_t i = 0; i < c.n_pa; ++i) {
            pa_jit[i] = rng.uniform_f(0.90f, 1.10f);
            for (uint32_t k = 0; k < c.k_sa_to_a; ++k)
                pa_sa_src[i * c.k_sa_to_a + k] = rng.randint(c.n_sa);
            for (uint32_t k = 0; k < c.k_rec_a; ++k) {
                uint32_t j = rng.randint(c.n_pa);
                if (j == i) j = (j + 1) % c.n_pa;
                pa_rec_src[i * c.k_rec_a + k] = j;
                pa_rec_w[i * c.k_rec_a + k] = c.w_init * rng.uniform_f(0.7f, 1.3f);
            }
            for (uint32_t k = 0; k < c.k_inh_a; ++k) {
                uint32_t j = rng.randint(c.n_pa);
                if (j == i) j = (j + 1) % c.n_pa;
                pa_inh_src[i * c.k_inh_a + k] = j;
            }
            for (uint32_t k = 0; k < c.k_bga_to_a; ++k)
                pa_bg_src[i * c.k_bga_to_a + k] = rng.randint(c.n_bga);
        }

        bga_x.resize(c.n_bga); bga_y.resize(c.n_bga); bga_om.resize(c.n_bga);
        for (uint32_t i = 0; i < c.n_bga; ++i) {
            float ph = rng.uniform_f(0.0f, 6.2831853f);
            bga_x[i] = 0.7f * std::cos(ph);
            bga_y[i] = 0.7f * std::sin(ph);
            bga_om[i] = rng.uniform_f(0.18f, 0.38f);
        }

        // Identify disjoint readout ensembles purely from initial random S_A -> Pool_A wiring
        std::vector<std::array<float, K>> proj(c.n_pa);
        for (uint32_t i = 0; i < c.n_pa; ++i) {
            uint32_t s_base = i * c.k_sa_to_a;
            for (int p = 0; p < K; ++p) {
                float sum = 0.0f;
                for (uint32_t k = 0; k < c.k_sa_to_a; ++k) sum += pat_masks[p][pa_sa_src[s_base + k]];
                proj[i][p] = sum / c.k_sa_to_a;
            }
        }
        node_owner.assign(c.n_pa, -1);
        pa_b_proj_mask.assign(c.n_pa, 0);
        for (uint32_t i = 0; i < c.n_pa; ++i) {
            if (proj[i][1] >= 0.125f) pa_b_proj_mask[i] = 1; // >=2 of 16 S_A inputs from B
        }
        for (int p = 0; p < K; ++p) {
            std::vector<std::pair<float, uint32_t>> scored;
            scored.reserve(c.n_pa);
            for (uint32_t i = 0; i < c.n_pa; ++i) {
                float mx_o = 0.0f;
                for (int q = 0; q < K; ++q) if (q != p) mx_o = std::max(mx_o, proj[i][q]);
                scored.push_back({proj[i][p] - 0.85f * mx_o, i});
            }
            std::sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
            ens[p].clear();
            for (size_t idx = 0; idx < scored.size() && ens[p].size() < 768; ++idx) {
                uint32_t nid = scored[idx].second;
                if (node_owner[nid] == -1) {
                    node_owner[nid] = p;
                    ens[p].push_back(nid);
                }
            }
        }
    }

    bool step(PersistentPool& pool, int sens_pat, float sens_weight,
              Bridge1V2Intervention iv = Bridge1V2Intervention::NONE,
              float idle_noise_boost = 0.0f) {
        const auto& c = cfg;
        const bool has_sens = (sens_pat >= 0 && sens_pat < K && sens_weight != 0.0f);
        if (has_sens) sensory_writes++;

        for (uint32_t i = 0; i < c.n_sa; ++i) {
            float drive = has_sens ? (sens_weight * pat_masks[sens_pat][i]) : 0.0f;
            sa_a_n[i] = std::clamp(0.40f * sa_a[i] + 0.60f * drive, 0.0f, 1.0f);
        }

        const bool cut_bga = (iv == Bridge1V2Intervention::ELAPSED_PASSIVE);
        const bool cut_rec = (iv == Bridge1V2Intervention::SHAM_IDLE);
        const bool freeze_plast = (iv == Bridge1V2Intervention::ELAPSED_PASSIVE || iv == Bridge1V2Intervention::FREEZE_PLAST);
        const bool has_mask = (pa_silence_mask.size() == c.n_pa);

        // Step BG_A locally-coupled phase oscillators (intermittent localized burst waves)
        std::vector<float> bx_n(c.n_bga), by_n(c.n_bga);
        for (uint32_t i = 0; i < c.n_bga; ++i) {
            float x = bga_x[i], y = bga_y[i], om = bga_om[i];
            uint32_t il = (i + c.n_bga - 1) % c.n_bga;
            uint32_t ir = (i + 1) % c.n_bga;
            float sx = 0.5f * (bga_x[il] + bga_x[ir]) - x;
            float sy = 0.5f * (bga_y[il] + bga_y[ir]) - y;
            float r2 = x * x + y * y;
            float rad = 0.25f * (0.64f - r2);
            bx_n[i] = x + 0.15f * (rad * x - om * y + 0.35f * sx);
            by_n[i] = y + 0.15f * (om * x + rad * y + 0.35f * sy);
        }
        bga_x.swap(bx_n); bga_y.swap(by_n);

        std::atomic<bool> ok{true};
        pool.parallel_for(c.n_pa, [&](uint32_t lo, uint32_t hi, uint32_t) {
            for (uint32_t i = lo; i < hi; ++i) {
                float jit = pa_jit[i];
                float sa_sum = 0.0f;
                uint32_t s_base = i * c.k_sa_to_a;
                for (uint32_t k = 0; k < c.k_sa_to_a; ++k) sa_sum += sa_a[pa_sa_src[s_base + k]];
                float coinc = c.sens_gain * std::max(0.0f, (sa_sum / c.k_sa_to_a) - 0.10f);

                float rec_drive = 0.0f, intra_a = 0.0f, rexc_nbr = 0.0f;
                uint32_t r_base = i * c.k_rec_a;
                if (!cut_rec) {
                    for (uint32_t k = 0; k < c.k_rec_a; ++k) {
                        uint32_t e = r_base + k;
                        uint32_t j = pa_rec_src[e];
                        float w = pa_rec_w[e];
                        rec_drive += w * pa_efast[j];
                        intra_a   += w * pa_a[j];
                        rexc_nbr  += w * pa_rexc[j];
                    }
                }

                float lat_inh = 0.0f;
                uint32_t inh_base = i * c.k_inh_a;
                for (uint32_t k = 0; k < c.k_inh_a; ++k) lat_inh += pa_a[pa_inh_src[inh_base + k]];
                lat_inh /= c.k_inh_a;

                float bg_pos = 0.0f;
                if (!cut_bga) {
                    uint32_t bg_base = i * c.k_bga_to_a;
                    for (uint32_t k = 0; k < c.k_bga_to_a; ++k) {
                        uint32_t j = pa_bg_src[bg_base + k];
                        bg_pos += std::max(0.0f, bga_x[j]);
                    }
                    bg_pos /= c.k_bga_to_a;
                }

                float u = pa_a[i], rec = pa_v[i], fat_q = pa_q[i], rexc = pa_rexc[i];
                float ready = std::max(0.0f, 1.0f - 1.5f * fat_q) * std::max(0.0f, 1.0f - 1.2f * rec);

                // Sparse endogenous ignition: only positive BG_A fluctuation * ready * rexc
                float endo_in = 0.0f;
                if (!cut_bga && !has_sens) {
                    float bg_mod = 0.45f + 0.55f * bg_pos;
                    endo_in = (c.endo_bg_gain + idle_noise_boost) * ready * rexc * bg_mod + 0.14f * ready * rexc_nbr;
                }
                float rexc_n = rexc;
                if (u > 0.14f) rexc_n = c.endo_rexc_dis * rexc;
                else rexc_n = std::min(1.0f, rexc + c.endo_rexc_rec * ready * (1.0f - rexc));

                float fat_term = c.fat_gain * fat_q * fat_q;
                float drive = jit * (coinc + endo_in + c.rec_drive_gain * rec_drive + c.intra_gain * intra_a
                                     - c.rec_inh_gain * rec - c.lat_inh_gain * lat_inh - fat_term);
                float th = c.fire_th * jit;
                float fire = (drive > th) ? (std::tanh(3.2f * (drive - th)) / (1.0f + c.div_norm * intra_a)) : 0.0f;

                float un = std::clamp(0.72f * u + 0.28f * fire, 0.0f, 0.60f);
                if (has_mask && pa_silence_mask[i] != 0) un = 0.0f;
                float vn = std::clamp(0.90f * rec + 0.10f * u, 0.0f, 1.0f);
                float qn = std::clamp((1.0f - c.fat_recov) * fat_q + c.fat_rate * std::max(0.0f, u - c.fat_th), 0.0f, 1.0f);

                float act_exc = std::max(0.0f, u - c.e_act_th);
                float efn = std::clamp(c.e_fast_decay * pa_efast[i] + c.e_fast_rate * act_exc, 0.0f, 1.0f);
                float esn = std::clamp(c.e_slow_decay * pa_eslow[i] + c.e_slow_rate * act_exc, 0.0f, 1.0f);

                pa_a_n[i] = un; pa_v_n[i] = vn; pa_q_n[i] = qn;
                pa_rexc_n[i] = rexc_n; pa_efast_n[i] = efn; pa_eslow_n[i] = esn;

                if (!freeze_plast) {
                    float post_exc = std::max(0.0f, un - c.post_plast_th);
                    float w_sum = 0.0f;
                    for (uint32_t k = 0; k < c.k_rec_a; ++k) {
                        uint32_t e = r_base + k;
                        uint32_t j = pa_rec_src[e];
                        float w = pa_rec_w[e];
                        float dw = -c.w_decay * (w - c.w_init);
                        if (post_exc > 0.0f) {
                            float ef = pa_efast[j];
                            float es = std::max(0.0f, pa_eslow[j] - c.e_slow_floor);
                            float asym = (pa_a[j] < c.pre_quiet_th) ? 1.0f : c.asym_coact;
                            if (ef > 0.02f) {
                                dw += c.eta_fast * asym * ef * post_exc * (c.w_max - w);
                            }
                            // Slow-trace offline consolidation (only when pre has decayed below pre_quiet_th)
                            if (es > 0.0f && pa_a[j] < c.pre_quiet_th) {
                                dw += c.eta_slow * es * post_exc * (c.w_max - w);
                            }
                        }
                        w = std::clamp(w + dw, 0.0f, c.w_max);
                        if (!std::isfinite(w)) ok.store(false, std::memory_order_relaxed);
                        pa_rec_w[e] = w;
                        w_sum += w;
                    }
                    if (w_sum > c.w_budget) {
                        float sc = c.w_budget / w_sum;
                        for (uint32_t k = 0; k < c.k_rec_a; ++k) pa_rec_w[r_base + k] *= sc;
                    }
                }
            }
        });

        sa_a.swap(sa_a_n);
        pa_a.swap(pa_a_n); pa_v.swap(pa_v_n); pa_q.swap(pa_q_n);
        pa_rexc.swap(pa_rexc_n); pa_efast.swap(pa_efast_n); pa_eslow.swap(pa_eslow_n);
        step_count++;
        return ok.load(std::memory_order_relaxed);
    }

    double ens_act(int p) const {
        double s = 0.0;
        for (uint32_t nid : ens[p]) s += pa_a[nid];
        return ens[p].empty() ? 0.0 : (s / ens[p].size());
    }

    double mean_w(int src_p, int dst_p) const {
        double s = 0.0; uint64_t cnt = 0;
        for (uint32_t i : ens[dst_p]) {
            uint32_t r_base = i * cfg.k_rec_a;
            for (uint32_t k = 0; k < cfg.k_rec_a; ++k) {
                if (node_owner[pa_rec_src[r_base + k]] == src_p) {
                    s += pa_rec_w[r_base + k];
                    cnt++;
                }
            }
        }
        return cnt > 0 ? (s / cnt) : 0.0;
    }
};

struct V2ArmResult {
    std::string arm;
    double one_hop = 0.0;
    double trans_intact = 0.0;
    double trans_cut_b = 0.0;
    double conv_cut_b = 0.0;
    double div_cut_b = 0.0;
    double rev_cut_b = 0.0;
    double nontrans_margin_cut_b = 0.0;
    double w_ab = 0.0;
    double w_bc = 0.0;
    double w_ac = 0.0;
    double w_ca = 0.0;
    double w_dg = 0.0;
    double w_ij = 0.0;
    double w_foil = 0.0;
    double idle_mean_pa = 0.0;
    uint64_t idle_sw = 0;
};

static V2ArmResult eval_v2_arm(const Bridge1V2State& trained, PersistentPool& pool,
                               const std::string& arm_name, uint32_t t_idle,
                               Bridge1V2Intervention idle_iv, float noise_boost = 0.0f) {
    Bridge1V2State st = trained;
    st.sensory_writes = 0;
    double pa_sum = 0.0;
    for (uint32_t t = 0; t < t_idle; ++t) {
        st.step(pool, -1, 0.0f, idle_iv, noise_boost);
        double sp = 0.0;
        for (uint32_t i = 0; i < st.cfg.n_pa; ++i) sp += st.pa_a[i];
        pa_sum += sp / st.cfg.n_pa;
    }

    V2ArmResult res;
    res.arm = arm_name;
    res.idle_mean_pa = (t_idle > 0) ? (pa_sum / t_idle) : 0.0;
    res.idle_sw = st.sensory_writes;
    res.w_ab = st.mean_w(0, 1);
    res.w_bc = st.mean_w(1, 2);
    res.w_ac = st.mean_w(0, 2);
    res.w_ca = st.mean_w(2, 0);
    res.w_dg = 0.5 * (st.mean_w(3, 4) + st.mean_w(4, 3));
    res.w_ij = 0.5 * (st.mean_w(7, 8) + st.mean_w(8, 7));
    double wf = 0.0; int wfc = 0;
    for (int f : {3, 4, 5, 6, 7, 8}) { wf += st.mean_w(0, f); wfc++; }
    res.w_foil = wf / wfc;

    auto probe_pair = [&](int cue_p, int tgt_p, bool cut_b) -> double {
        Bridge1V2State cur = st;
        std::fill(cur.pa_silence_mask.begin(), cur.pa_silence_mask.end(), uint8_t{0});
        for (uint32_t t = 0; t < 40; ++t) cur.step(pool, -1, 0.0f, Bridge1V2Intervention::FREEZE_PLAST);
        if (cut_b) {
            for (uint32_t i = 0; i < cur.cfg.n_pa; ++i) {
                if (cur.pa_b_proj_mask[i]) cur.pa_silence_mask[i] = 1; // zero unassigned relay leak!
            }
            for (uint32_t nid : cur.ens[1]) cur.pa_silence_mask[nid] = 1;
        }
        Bridge1V2State sp = cur, snp = cur;
        double mx_p = 0.0, mx_np = 0.0;
        for (uint32_t t = 0; t < 35; ++t) {
            int k = (t < 12) ? cue_p : -1;
            float w = (t < 12) ? 1.0f : 0.0f;
            sp.step(pool, k, w, Bridge1V2Intervention::FREEZE_PLAST);
            snp.step(pool, -1, 0.0f, Bridge1V2Intervention::FREEZE_PLAST);
            if (t >= 8) {
                mx_p = std::max(mx_p, sp.ens_act(tgt_p));
                mx_np = std::max(mx_np, snp.ens_act(tgt_p));
            }
        }
        return mx_p - mx_np;
    };

    double foil_0_intact = 0.0, foil_0_cutb = 0.0;
    for (int f : {3, 4, 5, 6, 7, 8}) {
        foil_0_intact += probe_pair(0, f, false);
        foil_0_cutb   += probe_pair(0, f, true);
    }
    foil_0_intact /= 6.0;
    foil_0_cutb   /= 6.0;

    res.one_hop = probe_pair(0, 1, false) - foil_0_intact;
    double ac_intact = probe_pair(0, 2, false);
    double ac_cutb   = probe_pair(0, 2, true);
    res.trans_intact = ac_intact - foil_0_intact;
    res.trans_cut_b  = ac_cutb - foil_0_cutb;
    res.conv_cut_b   = 0.5 * (probe_pair(3, 4, true) + probe_pair(4, 3, true));
    res.div_cut_b    = 0.5 * (probe_pair(7, 8, true) + probe_pair(8, 7, true));
    res.rev_cut_b    = probe_pair(2, 0, true);
    double max_conf  = std::max({res.conv_cut_b, res.div_cut_b, res.rev_cut_b});
    res.nontrans_margin_cut_b = ac_cutb - max_conf;
    return res;
}

} // namespace exp0012

int main(int argc, char** argv) {
    using namespace exp0012;
    auto t0 = std::chrono::steady_clock::now();
    std::string out_path = "runs/so05_disc/bridge1_v2_disc.json";
    if (argc > 1) out_path = argv[1];

    PersistentPool pool(8);
    std::vector<uint64_t> seeds = {4001, 4002, 4003, 4004};
    Bridge1V2Config cfg;

    // Interleaved premise pairs: (0->1) and (1->2) separated by >500 steps
    const std::array<std::pair<int, int>, 6> premises = {{
        {0, 1}, {3, 5}, {6, 7}, {1, 2}, {4, 5}, {6, 8}
    }};

    std::ofstream jf(out_path);
    jf << "{\n  \"results\": [\n";
    bool first = true;

    std::printf("=== SO-05 Epoch 2 Bridge 1 (K=9 WTA Replay + Slow Consolidation, N=16384, seeds 4001..4004) ===\n");
    for (uint64_t s : seeds) {
        Bridge1V2State st;
        st.init(cfg, s);
        for (uint32_t t = 0; t < 100; ++t) st.step(pool, -1, 0.0f);
        for (int ep = 0; ep < 6; ++ep) {
            for (const auto& pr : premises) {
                for (uint32_t t = 0; t < 12; ++t) st.step(pool, pr.first, 1.0f);
                for (uint32_t t = 0; t < 2; ++t)  st.step(pool, -1, 0.0f);
                for (uint32_t t = 0; t < 12; ++t) st.step(pool, pr.second, 1.0f);
                for (uint32_t t = 0; t < 120; ++t) st.step(pool, -1, 0.0f, Bridge1V2Intervention::FREEZE_PLAST);
            }
        }

        auto r_no  = eval_v2_arm(st, pool, "NO_IDLE",         0,    Bridge1V2Intervention::NONE);
        auto r_pas = eval_v2_arm(st, pool, "ELAPSED_PASSIVE", 1200, Bridge1V2Intervention::ELAPSED_PASSIVE);
        auto r_int = eval_v2_arm(st, pool, "INTACT_IDLE",     1200, Bridge1V2Intervention::NONE);
        // Dose-matched SHAM_IDLE (cut recurrent chaining, calibrate noise_boost to match INTACT_IDLE pa)
        float nb = 0.0f;
        V2ArmResult r_shm;
        for (int it = 0; it < 3; ++it) {
            r_shm = eval_v2_arm(st, pool, "SHAM_IDLE", 1200, Bridge1V2Intervention::SHAM_IDLE, nb);
            if (r_shm.idle_mean_pa > 1e-6 && std::abs(r_shm.idle_mean_pa - r_int.idle_mean_pa) / std::max(1e-6, r_int.idle_mean_pa) < 0.05) break;
            if (r_int.idle_mean_pa > r_shm.idle_mean_pa) nb += 0.25f * static_cast<float>((r_int.idle_mean_pa - r_shm.idle_mean_pa) / std::max(1e-4, r_shm.idle_mean_pa));
            else break;
        }

        for (const auto& r : {r_no, r_pas, r_shm, r_int}) {
            std::printf("  seed=%llu %-15s | 1hop=%.4f trans=%.4f cutB=%.4f | conv=%.4f div=%.4f rev=%.4f nt=%.4f | wAB=%.4f wAC=%.4f wCA=%.4f wDG=%.4f wF=%.4f | pa=%.4f sw=%llu\n",
                        (unsigned long long)s, r.arm.c_str(),
                        r.one_hop, r.trans_intact, r.trans_cut_b,
                        r.conv_cut_b, r.div_cut_b, r.rev_cut_b, r.nontrans_margin_cut_b,
                        r.w_ab, r.w_ac, r.w_ca, r.w_dg, r.w_foil, r.idle_mean_pa, (unsigned long long)r.idle_sw);
            if (!first) jf << ",\n";
            first = false;
            jf << "    {\"seed\":" << s << ",\"arm\":\"" << r.arm << "\""
               << ",\"one_hop\":" << r.one_hop << ",\"trans_intact\":" << r.trans_intact << ",\"trans_cut_b\":" << r.trans_cut_b
               << ",\"conv_cut_b\":" << r.conv_cut_b << ",\"div_cut_b\":" << r.div_cut_b << ",\"rev_cut_b\":" << r.rev_cut_b
               << ",\"nontrans_margin_cut_b\":" << r.nontrans_margin_cut_b
               << ",\"w_ab\":" << r.w_ab << ",\"w_bc\":" << r.w_bc << ",\"w_ac\":" << r.w_ac
               << ",\"w_ca\":" << r.w_ca << ",\"w_dg\":" << r.w_dg << ",\"w_ij\":" << r.w_ij << ",\"w_foil\":" << r.w_foil
               << ",\"idle_mean_pa\":" << r.idle_mean_pa << ",\"idle_sw\":" << r.idle_sw << "}";
        }
    }
    auto t1 = std::chrono::steady_clock::now();
    double sec = std::chrono::duration<double>(t1 - t0).count();
    jf << "\n  ],\n";

    // Conventional Baselines on exact K=9 relational graph (including Successor Representation TD(lambda))
    std::printf("\n=== CONVENTIONAL BASELINES (K=9) ===\n");
    constexpr int K = 9;
    auto eval_m = [&](const std::string& name, const std::array<std::array<double, K>, K>& M, bool two_hop) {
        auto sc = [&](int u, int v, bool cut_b) -> double {
            double d = M[u][v];
            if (!two_hop) return d;
            double h2 = 0.0;
            for (int m = 0; m < K; ++m) if (!(cut_b && m == 1)) h2 += M[u][m] * M[m][v];
            return d + h2;
        };
        auto foil = [&](bool cut_b) -> double {
            double f = 0.0; int c = 0;
            for (int v : {3, 4, 5, 6, 7, 8}) { f += sc(0, v, cut_b); c++; }
            return f / c;
        };
        double t_int = sc(0, 2, false) - foil(false);
        double t_cut = sc(0, 2, true)  - foil(true);
        double conv  = 0.5 * (sc(3, 4, true) + sc(4, 3, true));
        double div   = 0.5 * (sc(7, 8, true) + sc(8, 7, true));
        double rev   = sc(2, 0, true);
        double nt    = sc(0, 2, true) - std::max({conv, div, rev});
        std::printf("  %-18s | trans=%.4f cutB=%.4f | conv=%.4f div=%.4f rev=%.4f nt=%.4f\n",
                    name.c_str(), t_int, t_cut, conv, div, rev, nt);
        return std::string("    {\"model\":\"") + name + "\",\"trans_intact\":" + std::to_string(t_int) +
               ",\"trans_cut_b\":" + std::to_string(t_cut) + ",\"conv_cut_b\":" + std::to_string(conv) +
               ",\"div_cut_b\":" + std::to_string(div) + ",\"rev_cut_b\":" + std::to_string(rev) +
               ",\"nontrans_margin_cut_b\":" + std::to_string(nt) + "}";
    };
    jf << "  \"baselines\": [\n";
    {
        std::array<std::array<double, K>, K> M{};
        for (const auto& pr : premises) M[pr.first][pr.second] = 1.0;
        jf << eval_m("Explicit_2Hop", M, true) << ",\n";
    }
    {
        std::array<std::array<double, K>, K> M{};
        for (const auto& pr : premises) { M[pr.first][pr.second] = 1.0; M[pr.second][pr.first] = 1.0; }
        jf << eval_m("Static_Hebbian", M, false) << ",\n";
    }
    {
        // Online Successor Representation TD(lambda=0.0, gamma=0.7) learned from disjoint 1-step premises ONLY
        // Note: SR TD(0) CAN learn 2-step M[A][C] online if updated across A->B->C, OR stays 1-hop if episodes are disjoint!
        std::array<std::array<double, K>, K> M{};
        for (int i = 0; i < K; ++i) M[i][i] = 1.0;
        for (int ep = 0; ep < 20; ++ep) {
            for (const auto& pr : premises) {
                int s = pr.first, sp = pr.second;
                for (int j = 0; j < K; ++j) {
                    double target = ((j == s) ? 1.0 : 0.0) + 0.7 * M[sp][j];
                    M[s][j] += 0.25 * (target - M[s][j]);
                }
            }
        }
        jf << eval_m("Online_SR_TD", M, false) << "\n";
    }
    jf << "  ],\n  \"elapsed_sec\": " << sec << "\n}\n";
    jf.close();
    std::printf("Done in %.2f s -> %s\n", sec, out_path.c_str());
    return 0;
}
