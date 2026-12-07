#include "so04_family_f12.hpp"
#include "so04_fluid_apparatus.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <string>
#include <vector>

namespace exp0012 {

// ============================================================================
// Track 1: SO-04 Fixed-Role (K=4) CUT_B Mediator Ablation Diagnostic
// ============================================================================

inline bool cue_f12_local(const So02Graph& g, So04F12State& st, const So04F12Config& cfg,
                          PersistentPool& pool, int a_idx, uint32_t dur, uint64_t seed_base) {
    for (uint32_t t = 0; t < dur; ++t) {
        inject_so02_cue(g, st.p2.s, a_idx, t, 1.0f);
        if (!step_so04_f12(g, st, cfg, pool, So02Intervention::NONE, seed_base + t)) return false;
    }
    return true;
}

inline FastActSample sample_f12_local(const So02Graph& g, const So04F12State& st) {
    return sample_ab_means(g, st.p2.s);
}

inline void silence_f12_role(const So02Graph& g, So04F12State& st, int a_idx) {
    uint8_t target_role = static_cast<uint8_t>(a_idx + 1);
    for (uint32_t i = 0; i < g.N; ++i) {
        if (g.role[i] == target_role) {
            st.p2.s.a[i] = 0.0f;
            st.p2.s.e_fast[i] = 0.0f;
            st.p2.s.e_slow[i] = 0.0f;
            st.d_dend[i] = 0.0f;
        }
    }
}

struct Track1Arm {
    double ua_intact = 0.0;
    double ua_cut_b = 0.0;
    double ub_intact = 0.0;
    double ub_cut_b = 0.0;
    double w_xz = 0.0;
    double w_xw = 0.0;
};

static bool run_track1_f12_cutb(uint64_t seed, const So04F12Config& cfg, PersistentPool& pool,
                                Track1Arm& out_no_idle, Track1Arm& out_intact, Track1Arm& out_pas) {
    const uint32_t N = 16384;
    So02Graph g = build_so02_graph(N, 1, seed, cfg.p2.base.b_angle_jitter);
    So04F12State base;
    base.init(g, cfg, seed + 100);
    // Warmup 300 steps
    for (uint32_t t = 0; t < 300; ++t) {
        if (!step_so04_f12(g, base, cfg, pool, So02Intervention::NONE, seed + t)) return false;
    }

    // Two permutations: (X=0, Y=1, Z=2, W=3) and (X=2, Y=3, Z=0, W=1)
    const std::array<std::array<int, 4>, 2> perms = {{{0, 1, 2, 3}, {2, 3, 0, 1}}};
    out_no_idle = Track1Arm{};
    out_intact = Track1Arm{};
    out_pas = Track1Arm{};

    for (size_t vi = 0; vi < perms.size(); ++vi) {
        int X = perms[vi][0], Y = perms[vi][1], Z = perms[vi][2], W = perms[vi][3];
        uint64_t vb = seed + 300000 + vi * 80000;
        So04F12State exp = base;
        uint64_t sc = vb;
        for (int rep = 0; rep < 3; ++rep) {
            if (!cue_f12_local(g, exp, cfg, pool, X, 105, sc)) return false; sc += 200;
            if (!cue_f12_local(g, exp, cfg, pool, Y, 105, sc)) return false; sc += 200;
            for (uint32_t t = 0; t < 350; ++t) if (!step_so04_f12(g, exp, cfg, pool, So02Intervention::NONE, sc++)) return false;
            if (!cue_f12_local(g, exp, cfg, pool, Y, 105, sc)) return false; sc += 200;
            if (!cue_f12_local(g, exp, cfg, pool, Z, 105, sc)) return false; sc += 200;
            for (uint32_t t = 0; t < 350; ++t) if (!step_so04_f12(g, exp, cfg, pool, So02Intervention::NONE, sc++)) return false;
            if (!cue_f12_local(g, exp, cfg, pool, W, 105, sc)) return false; sc += 200;
            for (uint32_t t = 0; t < 350; ++t) if (!step_so04_f12(g, exp, cfg, pool, So02Intervention::NONE, sc++)) return false;
        }

        auto eval_arm = [&](uint32_t t_sil, So02Intervention iv, uint64_t sb, Track1Arm& res) -> bool {
            So04F12State st = exp;
            for (uint32_t t = 0; t < t_sil; ++t) {
                if (!step_so04_f12(g, st, cfg, pool, iv, sb + t)) return false;
            }
            auto wf = extract_p2_total_w(g, st.p2, cfg.p2);
            res.w_xz += wf[X][Z] * 0.5;
            res.w_xw += wf[X][W] * 0.5;

            auto probe = [&](bool cut_b, double& ua_out, double& ub_out) -> bool {
                So04F12State cur = st;
                double s_ua = 0.0, s_ub = 0.0;
                int bz = (Z + 3) % 4, bw = (W + 3) % 4;
                for (int ph = 0; ph < 2; ++ph) {
                    for (uint32_t w = 0; w < 200; ++w) {
                        auto sm = sample_f12_local(g, cur);
                        if (std::max({sm.a[0], sm.a[1], sm.a[2], sm.a[3]}) < 0.05) break;
                        if (!step_so04_f12(g, cur, cfg, pool, So02Intervention::NONE, sb + 10000 + ph * 800 + w)) return false;
                    }
                    So04F12State sp = cur, snp = cur;
                    double za = 0, wa = 0, zan = 0, wan = 0, zb = 0, wb = 0, zbn = 0, wbn = 0;
                    for (uint32_t t = 0; t < 200; ++t) {
                        if (t <= 16) inject_so02_cue(g, sp.p2.s, X, t, 1.0f);
                        if (cut_b) { silence_f12_role(g, sp, Y); silence_f12_role(g, snp, Y); }
                        if (!step_so04_f12(g, sp,  cfg, pool, So02Intervention::FREEZE_PLASTICITY, sb + 13000 + ph * 800 + t)) return false;
                        if (!step_so04_f12(g, snp, cfg, pool, So02Intervention::FREEZE_PLASTICITY, sb + 13000 + ph * 800 + t)) return false;
                        if (cut_b) { silence_f12_role(g, sp, Y); silence_f12_role(g, snp, Y); }
                        if (t >= 40 && t <= 190) {
                            auto mp = sample_f12_local(g, sp), mnp = sample_f12_local(g, snp);
                            if (t <= 160) { za = std::max(za, mp.a[Z]); wa = std::max(wa, mp.a[W]); zan = std::max(zan, mnp.a[Z]); wan = std::max(wan, mnp.a[W]); }
                            zb = std::max(zb, mp.b[bz]); wb = std::max(wb, mp.b[bw]); zbn = std::max(zbn, mnp.b[bz]); wbn = std::max(wbn, mnp.b[bw]);
                        }
                    }
                    s_ua += ((za - zan) - (wa - wan));
                    s_ub += ((zb - zbn) - (wb - wbn));
                    for (uint32_t adv = 0; adv < 80; ++adv) {
                        if (!step_so04_f12(g, cur, cfg, pool, So02Intervention::NONE, sb + 16000 + ph * 800 + adv)) return false;
                    }
                }
                ua_out += (s_ua * 0.5) * 0.5;
                ub_out += (s_ub * 0.5) * 0.5;
                return true;
            };
            if (!probe(false, res.ua_intact, res.ub_intact)) return false;
            if (!probe(true,  res.ua_cut_b,  res.ub_cut_b))  return false;
            return true;
        };

        if (!eval_arm(0,    So02Intervention::NONE,        vb + 10000, out_no_idle)) return false;
        if (!eval_arm(2000, So02Intervention::NONE,        vb + 20000, out_intact))  return false;
        if (!eval_arm(2000, So02Intervention::CUT_BG_TO_A, vb + 30000, out_pas))     return false;
    }
    return true;
}

// ============================================================================
// Track 2: Distributed Fluid K=12 Relational Synthesis + Non-Transitive Probe
// ============================================================================

struct Bridge1FluidMods {
    std::string name = "SO04_Fluid_Unified";
    float pat_sa_frac = 0.18f;
    bool  ortho_sa = false;
    float asym_coact_override = -1.0f; // <0 means use cfg.asym_coact (0.35)
    float e_fast_decay_override = -1.0f;
    float e_slow_decay_override = -1.0f;
    float eta_fast_override = -1.0f;
    float eta_slow_override = -1.0f;
    float w_decay_override = -1.0f;
    float w_budget_override = -1.0f;
    float rec_drive_override = -1.0f;
    float endo_bg_override = -1.0f;
    bool  use_ltd_anti = false;
    float eta_ltd = 0.02f;
    bool  use_replay_wta = false; // stronger lateral inhibition during idle for sharper sequential replay
    float lat_inh_idle_mult = 1.0f;
};

struct FluidK12Workspace {
    So04FluidState st;
    static constexpr int K = 12;
    std::array<std::vector<float>, K> pat_masks;
    std::array<std::vector<uint32_t>, K> ens; // disjoint top-160 Pool_A nodes per pattern
    std::vector<int> node_owner; // -1 or 0..K-1

    void init(const So04FluidConfig& cfg, const Bridge1FluidMods& mods, uint64_t seed) {
        st.init(cfg, seed);
        Rng rng(seed ^ 0x51A7BEEFULL);
        for (int p = 0; p < K; ++p) {
            pat_masks[p].assign(cfg.n_sa, 0.0f);
            if (mods.ortho_sa) {
                uint32_t blk = cfg.n_sa / K;
                uint32_t lo = static_cast<uint32_t>(p) * blk;
                uint32_t hi = std::min(cfg.n_sa, lo + blk);
                for (uint32_t i = lo; i < hi; ++i) pat_masks[p][i] = 1.0f;
            } else {
                for (uint32_t i = 0; i < cfg.n_sa; ++i) {
                    if (rng.uniform01_f() < mods.pat_sa_frac) pat_masks[p][i] = 1.0f;
                }
            }
        }
        // Compute structural S_A -> Pool_A projection margin (zero training leakage)
        std::vector<std::array<float, K>> proj(cfg.n_pa);
        for (uint32_t i = 0; i < cfg.n_pa; ++i) {
            uint32_t s_base = i * cfg.k_sa_to_a;
            for (int p = 0; p < K; ++p) {
                float sum = 0.0f;
                for (uint32_t k = 0; k < cfg.k_sa_to_a; ++k) {
                    sum += pat_masks[p][st.pa_sa_src[s_base + k]];
                }
                proj[i][p] = sum / cfg.k_sa_to_a;
            }
        }
        node_owner.assign(cfg.n_pa, -1);
        for (int p = 0; p < K; ++p) {
            std::vector<std::pair<float, uint32_t>> scored;
            scored.reserve(cfg.n_pa);
            for (uint32_t i = 0; i < cfg.n_pa; ++i) {
                float mx_other = 0.0f;
                for (int q = 0; q < K; ++q) if (q != p) mx_other = std::max(mx_other, proj[i][q]);
                scored.push_back({proj[i][p] - 0.85f * mx_other, i});
            }
            std::sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
            ens[p].clear();
            for (size_t idx = 0; idx < scored.size() && ens[p].size() < 256; ++idx) {
                uint32_t nid = scored[idx].second;
                if (node_owner[nid] == -1) {
                    node_owner[nid] = p;
                    ens[p].push_back(nid);
                }
            }
        }
    }

    bool step_k12(PersistentPool& pool, int sens_pat, float sens_weight,
                  const Bridge1FluidMods& mods,
                  So04FluidIntervention iv = So04FluidIntervention::NONE,
                  bool force_freeze_plast = false) {
        if (!std::isfinite(sens_weight)) return false;
        const auto& c = st.cfg;
        const bool has_sens = (sens_pat >= 0 && sens_pat < K && sens_weight != 0.0f);
        if (has_sens) st.sensory_writes++;

        for (uint32_t i = 0; i < c.n_sa; ++i) {
            float drive = has_sens ? (sens_weight * pat_masks[sens_pat][i]) : 0.0f;
            float an = std::clamp(0.45f * st.sa_a[i] + 0.55f * drive, 0.0f, 1.0f);
            float rn = std::clamp(0.65f * st.sa_r[i] + 0.35f * an, 0.0f, 1.0f);
            st.sa_a_n[i] = an;
            st.sa_r_n[i] = rn;
        }

        const bool cut_bga = (iv == So04FluidIntervention::CUT_BG_A);
        const bool cut_inter = (iv == So04FluidIntervention::CUT_INTER_A);
        const bool cut_eba = (iv == So04FluidIntervention::CUT_EB_TO_A);
        const bool freeze_plast = force_freeze_plast || (iv == So04FluidIntervention::FREEZE_PLASTICITY);
        const float inv_tau_stp = 1.0f / std::max(1.0f, c.tau_rec_stp);
        const bool has_mask = (st.pa_silence_mask.size() == c.n_pa);

        const float asym_coact = (mods.asym_coact_override >= 0.0f) ? mods.asym_coact_override : c.asym_coact;
        const float ef_dec = (mods.e_fast_decay_override >= 0.0f) ? mods.e_fast_decay_override : c.e_fast_decay;
        const float es_dec = (mods.e_slow_decay_override >= 0.0f) ? mods.e_slow_decay_override : c.e_slow_decay;
        const float eta_fast = (mods.eta_fast_override >= 0.0f) ? mods.eta_fast_override : c.eta_fast;
        const float eta_slow = (mods.eta_slow_override >= 0.0f) ? mods.eta_slow_override : c.eta_slow;
        const float w_decay = (mods.w_decay_override >= 0.0f) ? mods.w_decay_override : c.w_decay;
        const float w_budget = (mods.w_budget_override >= 0.0f) ? mods.w_budget_override : c.w_budget_a;
        const float rec_drive_gain = (mods.rec_drive_override >= 0.0f) ? mods.rec_drive_override : c.rec_drive_gain;
        const float endo_bg_gain = (mods.endo_bg_override >= 0.0f) ? mods.endo_bg_override : c.endo_bg_gain;
        const float lat_inh_eff = (!has_sens && mods.use_replay_wta) ? (c.lat_inh_a * mods.lat_inh_idle_mult) : c.lat_inh_a;

        std::atomic<bool> step_finite{true};
        pool.parallel_for(c.n_pa, [&](uint32_t lo, uint32_t hi, uint32_t) {
            for (uint32_t i = lo; i < hi; ++i) {
                float jit = st.pa_jit[i];
                float sa_sum = 0.0f;
                uint32_t s_base = i * c.k_sa_to_a;
                for (uint32_t k = 0; k < c.k_sa_to_a; ++k) sa_sum += st.sa_a[st.pa_sa_src[s_base + k]];
                float coinc = c.sens_gain * std::max(0.0f, (sa_sum / c.k_sa_to_a) - 0.10f);

                float rec_drive = 0.0f, intra_a = 0.0f;
                uint32_t r_base = i * c.k_rec_a;
                if (!cut_inter) {
                    for (uint32_t k = 0; k < c.k_rec_a; ++k) {
                        uint32_t e = r_base + k;
                        uint32_t j = st.pa_rec_src[e];
                        float x = st.pa_rec_xstp[e];
                        float w = st.pa_rec_w[e];
                        rec_drive += w * x * st.pa_efast[j];
                        intra_a += w * x * st.pa_a[j];
                        float pre_exc = std::max(0.0f, st.pa_a[j] - c.th_pre_stp);
                        float xc = std::clamp(x + (1.0f - x) * inv_tau_stp - c.u_stp * x * pre_exc, c.x_stp_min, 1.0f);
                        st.pa_rec_xstp[e] = xc;
                    }
                }

                float lat_inh = 0.0f, nu_nbr = 0.0f;
                uint32_t inh_base = i * c.k_inh_a;
                for (uint32_t k = 0; k < c.k_inh_a; ++k) {
                    uint32_t j = st.pa_inh_src[inh_base + k];
                    lat_inh += st.pa_a[j];
                    nu_nbr += st.pa_nu[j];
                }
                lat_inh /= c.k_inh_a;
                nu_nbr /= c.k_inh_a;

                float delta_nov = std::max(0.0f, coinc - c.kappa_nov * rec_drive);
                float nu_n = std::clamp((1.0f - c.g_nu) * st.pa_nu[i] + c.a_nu * delta_nov, 0.0f, 1.0f);
                float hb_in = (coinc <= 0.0f) ? (c.a_h * std::max(0.0f, st.pa_a[i] - c.th_h)) : 0.0f;
                float hb_n = std::clamp((1.0f - c.g_h) * st.pa_hb[i] + hb_in - c.d_h * nu_n, 0.0f, 1.0f);
                float mod_suppress = std::max(c.min_mod, 1.0f - c.c_h * st.pa_hb[i]) / (1.0f + c.c_nu * nu_nbr);
                float coinc_eff = coinc * (1.0f + c.g_sens_nov * nu_n);
                float yield_mod = (c.so04_nov_yield_gain > 0.0f && coinc <= 0.01f)
                                  ? std::max(0.15f, 1.0f - c.so04_nov_yield_gain * nu_nbr) : 1.0f;

                float bg_in = 0.0f, bg_m = 0.0f, bg_x = 0.0f;
                if (!cut_bga) {
                    uint32_t bg_base = i * c.k_bga_to_a;
                    for (uint32_t k = 0; k < c.k_bga_to_a; ++k) {
                        uint32_t j = st.pa_bg_src[bg_base + k];
                        bg_in += std::hypot(st.bga_x[j], st.bga_y[j]);
                        bg_x += st.bga_x[j];
                        bg_m += st.bga_m[j];
                    }
                    bg_in /= c.k_bga_to_a; bg_x /= c.k_bga_to_a; bg_m /= c.k_bga_to_a;
                }

                float eb_mod = 0.0f;
                if (!cut_eba) {
                    float eb4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    uint32_t eb_base = i * c.k_eb_to_a;
                    for (uint32_t k = 0; k < c.k_eb_to_a; ++k) {
                        uint32_t j = st.pa_eb_src[eb_base + k] * 4;
                        for (int d = 0; d < 4; ++d) eb4[d] += st.eb_vec[j + d];
                    }
                    float inv_eb = 1.0f / c.k_eb_to_a;
                    float dot_eb = 0.0f;
                    const float* rba = &st.pa_rba[i * 4];
                    for (int d = 0; d < 4; ++d) dot_eb += (eb4[d] * inv_eb) * rba[d];
                    eb_mod = c.eb_to_a_gain * std::max(0.0f, dot_eb);
                }

                float u = st.pa_a[i], rec = st.pa_v[i], mod_g = st.pa_m[i], fat_q = st.pa_q[i];
                float ready = std::max(0.0f, 1.0f - 1.6f * fat_q);
                ready = ready * ready * std::max(0.0f, 1.0f - 1.3f * rec);

                float rexc = st.pa_rexc[i];
                float endo_in = 0.0f;
                if (!cut_bga && bg_in > 0.05f) {
                    float bg_gate = std::min(1.0f, bg_in / 0.45f);
                    float local_pos = 0.55f + 0.45f * std::max(0.0f, bg_x);
                    endo_in = yield_mod * mod_suppress * ready * bg_gate * (endo_bg_gain * rexc * local_pos);
                }
                float rexc_n = rexc;
                if (u > 0.14f) rexc_n = c.endo_disch_decay * rexc;
                else if (lat_inh > 0.10f) rexc_n = 0.985f * rexc;
                else if (!cut_bga && bg_in > 0.05f) {
                    rexc_n = std::min(1.0f, rexc + c.endo_charge_rate * bg_in * ready * (1.0f - rexc));
                }

                float bg_gate_p = (!cut_bga && bg_in > 0.05f) ? std::min(1.0f, bg_in / 0.45f) : 0.0f;
                float plastic_in = yield_mod * mod_suppress * ready * (c.bg_gate_floor + (1.0f - c.bg_gate_floor) * bg_gate_p)
                                   * rec_drive_gain * rec_drive;
                float bg_eff = c.bg_to_rec_a * (0.4f * bg_in + 1.2f * bg_m);
                float fat_scale = (c.so04_sens_fat_bypass > 0.0f && coinc_eff > 0.05f)
                                  ? std::max(0.25f, 1.0f - c.so04_sens_fat_bypass * std::min(1.0f, coinc_eff)) : 1.0f;
                float fat_term = fat_scale * c.fat_gain_a * fat_q * fat_q;

                float drive = jit * (coinc_eff + endo_in + plastic_in + eb_mod
                                     + yield_mod * mod_suppress * (0.35f + 0.40f * mod_g + bg_eff) * intra_a
                                     - c.rec_inh_a * rec - lat_inh_eff * lat_inh - fat_term - c.c_nbr_inh * nu_nbr - c.c_h_inh * st.pa_hb[i]);
                float th = (c.fire_th_a + c.so04_bcm_gain * st.pa_bcm[i]) * jit;
                float fire = (drive > th) ? (std::tanh(3.2f * (drive - th)) / (1.0f + c.div_norm_a * intra_a)) : 0.0f;

                float un = std::clamp(0.74f * u + 0.26f * fire, 0.0f, 0.60f);
                if (has_mask && st.pa_silence_mask[i] != 0) un = 0.0f;
                float vn = std::clamp(0.90f * rec + 0.10f * u, 0.0f, 1.0f);
                float mn = std::clamp(0.95f * mod_g + 0.07f * std::max(0.0f, u - 0.14f) - 0.010f * rec, 0.0f, 1.0f);
                float f_in = std::max(0.0f, u - c.fat_th_a);
                float qn = std::clamp((1.0f - c.fat_recov_a) * fat_q + c.fat_rate_a * f_in, 0.0f, 1.0f);

                float act_exc = std::max(0.0f, u - c.e_act_th);
                float efn = std::clamp(ef_dec * st.pa_efast[i] + c.e_fast_rate * act_exc, 0.0f, 1.0f);
                float esn = std::clamp(es_dec * st.pa_eslow[i] + c.e_slow_rate * act_exc, 0.0f, 1.0f);
                float bcm_n = (c.so04_bcm_gain > 0.0f)
                              ? std::clamp((1.0f - c.so04_bcm_decay) * st.pa_bcm[i] + c.so04_bcm_rate * std::max(0.0f, u - 0.02f), 0.0f, 1.0f)
                              : 0.0f;

                st.pa_a_n[i] = un; st.pa_v_n[i] = vn; st.pa_m_n[i] = mn; st.pa_q_n[i] = qn;
                st.pa_rexc_n[i] = rexc_n; st.pa_efast_n[i] = efn; st.pa_eslow_n[i] = esn;
                st.pa_nu_n[i] = nu_n; st.pa_hb_n[i] = hb_n; st.pa_bcm_n[i] = bcm_n;

                if (!freeze_plast && (eta_fast > 0.0f || eta_slow > 0.0f)) {
                    float eta_eff = std::max(0.15f, 1.0f - 0.6f * st.pa_hb[i]) * (1.0f + 0.8f * nu_n);
                    float post_exc = std::max(0.0f, un - c.post_plast_th);
                    float w_sum = 0.0f;
                    for (uint32_t k = 0; k < c.k_rec_a; ++k) {
                        uint32_t e = r_base + k;
                        uint32_t j = st.pa_rec_src[e];
                        float w = st.pa_rec_w[e];
                        float dw = -w_decay * (w - c.w_init);
                        if (post_exc > 0.0f) {
                            float ef = st.pa_efast[j];
                            float es_eff = std::max(0.0f, st.pa_eslow[j] - c.e_slow_floor);
                            float asym = (st.pa_a[j] < 0.12f) ? 1.0f : asym_coact;
                            if (ef > 0.02f || es_eff > 0.0f) {
                                dw += eta_eff * asym * (eta_fast * ef + eta_slow * es_eff) * post_exc * (c.w_max - w);
                            } else if (mods.use_ltd_anti && st.pa_eslow[j] < 0.05f) {
                                dw -= mods.eta_ltd * post_exc * std::max(0.0f, w - c.w_init);
                            }
                        }
                        w = std::clamp(w + dw, 0.0f, c.w_max);
                        if (!std::isfinite(w)) step_finite.store(false, std::memory_order_relaxed);
                        st.pa_rec_w[e] = w;
                        w_sum += w;
                    }
                    if (w_sum > w_budget) {
                        float sc = w_budget / w_sum;
                        for (uint32_t k = 0; k < c.k_rec_a; ++k) st.pa_rec_w[r_base + k] *= sc;
                    }
                }
            }
        });

        // 3. E_A, 4. Pool_B, 5. E_B, 6. BG_A, 7. BG_B: delegate to exact fluid helper by running
        // the remaining pools identically to So04FluidState::step
        for (uint32_t i = 0; i < c.n_ea; ++i) {
            float pa4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            uint32_t p_base = i * c.k_pa_to_ea;
            for (uint32_t k = 0; k < c.k_pa_to_ea; ++k) {
                uint32_t j = st.ea_pa_src[p_base + k];
                float act = std::max(0.0f, st.pa_a[j] - c.emit_thresh);
                if (act > 0.0f) {
                    const float* cj = &st.pa_c[j * 4];
                    for (int d = 0; d < 4; ++d) pa4[d] += act * cj[d];
                }
            }
            float nbr4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            uint32_t n_base = i * c.k_ea_nbr;
            for (uint32_t k = 0; k < c.k_ea_nbr; ++k) {
                uint32_t j = st.ea_nbr_src[n_base + k] * 4;
                for (int d = 0; d < 4; ++d) nbr4[d] += st.ea_vec[j + d];
            }
            float inv_p = 1.0f / c.k_pa_to_ea, inv_n = 1.0f / c.k_ea_nbr;
            float n2 = 0.0f;
            float out4[4];
            for (int d = 0; d < 4; ++d) {
                out4[d] = c.emit_decay * st.ea_vec[i * 4 + d] + c.emit_nbr * (nbr4[d] * inv_n) + c.emit_gain * (pa4[d] * inv_p);
                n2 += out4[d] * out4[d];
            }
            float mag = std::sqrt(n2);
            if (mag > 1.0f) for (int d = 0; d < 4; ++d) out4[d] /= mag;
            for (int d = 0; d < 4; ++d) st.ea_vec_n[i * 4 + d] = out4[d];
        }

        // BG_A Stuart-Landau
        const float cos_f = std::cos(c.bg_frust), sin_f = std::sin(c.bg_frust);
        for (uint32_t i = 0; i < c.n_bga; ++i) {
            float x = st.bga_x[i], y = st.bga_y[i], fat_v = st.bga_v[i];
            float sx = 0.0f, sy = 0.0f, nbr_amp = 0.0f, rec_mod = 0.0f;
            uint32_t nb = i * c.k_bg_nbr;
            for (uint32_t k = 0; k < c.k_bg_nbr; ++k) {
                uint32_t j = st.bga_nbr_src[nb + k];
                float xj = st.bga_x[j], yj = st.bga_y[j];
                sx += (xj - x); sy += (yj - y);
                nbr_amp += std::hypot(xj, yj);
            }
            sx /= c.k_bg_nbr; sy /= c.k_bg_nbr; nbr_amp /= c.k_bg_nbr;
            uint32_t rb = i * c.k_rec_to_bg;
            for (uint32_t k = 0; k < c.k_rec_to_bg; ++k) {
                uint32_t j = st.bga_rec_src[rb + k];
                rec_mod += st.pa_a[j] + 0.7f * st.pa_m[j];
            }
            rec_mod /= c.k_rec_to_bg;
            float rm_eff = c.rec_to_bg * rec_mod;
            float r2 = x * x + y * y;
            float amp = std::sqrt(r2);
            float bga_frate = c.bg_fatigue_rate * c.so04_bga_fat_mult;
            float bga_frec = c.bg_fatigue_recov * c.so04_bga_fat_mult;
            float homeo = -c.bg_fatigue_gain * fat_v - c.bg_amp_inh * nbr_amp - 0.10f * st.bga_m[i];
            float rad = (c.bg_rad_base + 0.25f * rm_eff + homeo) + 1.25f * r2 - 1.35f * r2 * r2;
            float om = st.bga_om[i] * (1.0f + 0.25f * rm_eff);
            float csx = cos_f * sx - sin_f * sy;
            float csy = sin_f * sx + cos_f * sy;
            float xn = std::clamp(x + 0.10f * (rad * x - om * y + c.bg_diff * csx), -1.5f, 1.5f);
            float yn = std::clamp(y + 0.10f * (om * x + rad * y + c.bg_diff * csy), -1.5f, 1.5f);
            float mn = std::clamp(c.bg_m_decay * st.bga_m[i] + c.bg_m_rate * rm_eff, 0.0f, 1.0f);
            float vn = std::clamp((1.0f - bga_frec) * fat_v + bga_frate * std::max(0.0f, amp - c.bg_fatigue_th), 0.0f, 1.0f);
            st.bga_x_n[i] = xn; st.bga_y_n[i] = yn; st.bga_m_n[i] = mn; st.bga_v_n[i] = vn;
        }

        st.sa_a.swap(st.sa_a_n); st.sa_r.swap(st.sa_r_n);
        st.pa_a.swap(st.pa_a_n); st.pa_v.swap(st.pa_v_n); st.pa_m.swap(st.pa_m_n); st.pa_q.swap(st.pa_q_n);
        st.pa_rexc.swap(st.pa_rexc_n); st.pa_efast.swap(st.pa_efast_n); st.pa_eslow.swap(st.pa_eslow_n);
        st.pa_nu.swap(st.pa_nu_n); st.pa_hb.swap(st.pa_hb_n); st.pa_bcm.swap(st.pa_bcm_n);
        st.ea_vec.swap(st.ea_vec_n);
        st.bga_x.swap(st.bga_x_n); st.bga_y.swap(st.bga_y_n); st.bga_m.swap(st.bga_m_n); st.bga_v.swap(st.bga_v_n);
        st.step_count++;
        return step_finite.load(std::memory_order_relaxed);
    }

    double ens_act(int p) const {
        double s = 0.0;
        for (uint32_t nid : ens[p]) s += st.pa_a[nid];
        return ens[p].empty() ? 0.0 : (s / ens[p].size());
    }

    double mean_w(int src_p, int dst_p) const {
        double s = 0.0; uint64_t cnt = 0;
        for (uint32_t i : ens[dst_p]) {
            uint32_t r_base = i * st.cfg.k_rec_a;
            for (uint32_t k = 0; k < st.cfg.k_rec_a; ++k) {
                uint32_t j = st.pa_rec_src[r_base + k];
                if (node_owner[j] == src_p) {
                    s += st.pa_rec_w[r_base + k];
                    cnt++;
                }
            }
        }
        return cnt > 0 ? (s / cnt) : 0.0;
    }
};

struct Track2Result {
    std::string arm;
    double one_hop = 0.0;
    double trans_intact = 0.0;
    double trans_cut_b = 0.0;
    double conv_confound_cut_b = 0.0;
    double div_confound_cut_b = 0.0;
    double rev_confound_cut_b = 0.0;
    double nontrans_margin_cut_b = 0.0;
    double w_ab = 0.0;
    double w_ac = 0.0;
    double w_afoil = 0.0;
    double w_ca = 0.0;
    double idle_mean_pa = 0.0;
    uint64_t idle_sensory_writes = 0;
};

static Track2Result run_track2_arm(const FluidK12Workspace& trained, const Bridge1FluidMods& mods,
                                   PersistentPool& pool, const std::string& arm_name,
                                   uint32_t t_idle, So04FluidIntervention idle_iv, bool freeze_idle) {
    FluidK12Workspace ws = trained;
    ws.st.sensory_writes = 0;
    double pa_sum = 0.0;
    for (uint32_t t = 0; t < t_idle; ++t) {
        ws.step_k12(pool, -1, 0.0f, mods, idle_iv, freeze_idle);
        double step_pa = 0.0;
        for (uint32_t i = 0; i < ws.st.cfg.n_pa; ++i) step_pa += ws.st.pa_a[i];
        pa_sum += step_pa / ws.st.cfg.n_pa;
    }

    Track2Result res;
    res.arm = arm_name;
    res.idle_mean_pa = (t_idle > 0) ? (pa_sum / t_idle) : 0.0;
    res.idle_sensory_writes = ws.st.sensory_writes;
    res.w_ab = 0.5 * (ws.mean_w(0, 1) + ws.mean_w(3, 4));
    res.w_ac = 0.5 * (ws.mean_w(0, 2) + ws.mean_w(3, 5));
    res.w_ca = 0.5 * (ws.mean_w(2, 0) + ws.mean_w(5, 3));
    double wf_sum = 0.0; int wf_cnt = 0;
    for (int f : {4, 5, 6, 7, 8, 9, 10, 11}) { wf_sum += ws.mean_w(0, f); wf_cnt++; }
    for (int f : {0, 1, 2, 6, 7, 8, 9, 10, 11}) { wf_sum += ws.mean_w(3, f); wf_cnt++; }
    res.w_afoil = wf_sum / wf_cnt;

    auto probe_pair = [&](int cue_p, int tgt_p, bool cut_b) -> double {
        FluidK12Workspace cur = ws;
        std::fill(cur.st.pa_silence_mask.begin(), cur.st.pa_silence_mask.end(), uint8_t{0});
        for (uint32_t t = 0; t < 40; ++t) cur.step_k12(pool, -1, 0.0f, mods, So04FluidIntervention::FREEZE_PLASTICITY, true);
        if (cut_b) {
            for (uint32_t nid : cur.ens[1]) cur.st.pa_silence_mask[nid] = 1;
            for (uint32_t nid : cur.ens[4]) cur.st.pa_silence_mask[nid] = 1;
        }
        FluidK12Workspace sp = cur, snp = cur;
        double mx_p = 0.0, mx_np = 0.0;
        for (uint32_t t = 0; t < 28; ++t) {
            int k = (t < 12) ? cue_p : -1;
            float w = (t < 12) ? 1.0f : 0.0f;
            sp.step_k12(pool, k, w, mods, So04FluidIntervention::FREEZE_PLASTICITY, true);
            snp.step_k12(pool, -1, 0.0f, mods, So04FluidIntervention::FREEZE_PLASTICITY, true);
            if (t >= 8) {
                mx_p = std::max(mx_p, sp.ens_act(tgt_p));
                mx_np = std::max(mx_np, snp.ens_act(tgt_p));
            }
        }
        return mx_p - mx_np;
    };

    auto eval_trans = [&](bool cut_b) -> double {
        double a02 = probe_pair(0, 2, cut_b);
        double f0 = 0.0; int c0 = 0;
        for (int f : {4, 5, 6, 7, 8, 9, 10, 11}) { f0 += probe_pair(0, f, cut_b); c0++; }
        double a35 = probe_pair(3, 5, cut_b);
        double f3 = 0.0; int c3 = 0;
        for (int f : {0, 1, 2, 6, 7, 8, 9, 10, 11}) { f3 += probe_pair(3, f, cut_b); c3++; }
        return 0.5 * ((a02 - f0 / c0) + (a35 - f3 / c3));
    };

    res.one_hop = 0.5 * ((probe_pair(0, 1, false) - probe_pair(0, 6, false)) + (probe_pair(3, 4, false) - probe_pair(3, 6, false)));
    res.trans_intact = eval_trans(false);
    res.trans_cut_b = eval_trans(true);
    res.conv_confound_cut_b = 0.5 * (probe_pair(6, 7, true) + probe_pair(7, 6, true));
    res.div_confound_cut_b = 0.5 * (probe_pair(10, 11, true) + probe_pair(11, 10, true));
    res.rev_confound_cut_b = 0.5 * (probe_pair(2, 0, true) + probe_pair(5, 3, true));
    double valid_raw = 0.5 * (probe_pair(0, 2, true) + probe_pair(3, 5, true));
    double max_conf = std::max({res.conv_confound_cut_b, res.div_confound_cut_b, res.rev_confound_cut_b});
    res.nontrans_margin_cut_b = valid_raw - max_conf;
    return res;
}

static FluidK12Workspace train_fluid_k12(const So04FluidConfig& cfg, const Bridge1FluidMods& mods,
                                         PersistentPool& pool, uint64_t seed, int epochs = 3, uint32_t cue_dur = 12, uint32_t gap_dur = 0) {
    FluidK12Workspace ws;
    ws.init(cfg, mods, seed);
    for (uint32_t t = 0; t < 200; ++t) ws.step_k12(pool, -1, 0.0f, mods);
    // Interleave premises so A->B (0->1) and B->C (1->2) are separated by 3 other episodes (>300 steps)
    const std::array<std::pair<int, int>, 8> premises = {{
        {0, 1}, {3, 4}, {6, 8}, {9, 10}, {1, 2}, {4, 5}, {7, 8}, {9, 11}
    }};
    for (int ep = 0; ep < epochs; ++ep) {
        for (const auto& pr : premises) {
            for (uint32_t t = 0; t < cue_dur; ++t) ws.step_k12(pool, pr.first, 1.0f, mods);
            for (uint32_t t = 0; t < gap_dur; ++t) ws.step_k12(pool, -1, 0.0f, mods);
            for (uint32_t t = 0; t < cue_dur; ++t) ws.step_k12(pool, pr.second, 1.0f, mods);
            for (uint32_t t = 0; t < 80; ++t) ws.step_k12(pool, -1, 0.0f, mods);
        }
    }
    return ws;
}

struct ConvBaselineRes {
    std::string name;
    double trans_intact = 0.0;
    double trans_cut_b = 0.0;
    double conv_cut_b = 0.0;
    double div_cut_b = 0.0;
    double rev_cut_b = 0.0;
    double nontrans_margin_cut_b = 0.0;
};

static std::vector<ConvBaselineRes> run_conventional_baselines() {
    constexpr int K = 12;
    const std::array<std::pair<int, int>, 8> premises = {{
        {0, 1}, {3, 4}, {6, 8}, {9, 10}, {1, 2}, {4, 5}, {7, 8}, {9, 11}
    }};
    auto eval_matrix = [&](const std::array<std::array<double, K>, K>& M, bool two_hop) {
        auto score = [&](int u, int v, bool cut_b) -> double {
            double direct = M[u][v];
            if (!two_hop) return direct;
            double h2 = 0.0;
            for (int m = 0; m < K; ++m) {
                if (cut_b && (m == 1 || m == 4)) continue;
                h2 += M[u][m] * M[m][v];
            }
            return direct + h2;
        };
        auto eval_t = [&](bool cut_b) -> double {
            double a02 = score(0, 2, cut_b), f0 = 0.0; int c0 = 0;
            for (int f : {4, 5, 6, 7, 8, 9, 10, 11}) { f0 += score(0, f, cut_b); c0++; }
            double a35 = score(3, 5, cut_b), f3 = 0.0; int c3 = 0;
            for (int f : {0, 1, 2, 6, 7, 8, 9, 10, 11}) { f3 += score(3, f, cut_b); c3++; }
            return 0.5 * ((a02 - f0 / c0) + (a35 - f3 / c3));
        };
        ConvBaselineRes r;
        r.trans_intact = eval_t(false);
        r.trans_cut_b = eval_t(true);
        r.conv_cut_b = 0.5 * (score(6, 7, true) + score(7, 6, true));
        r.div_cut_b = 0.5 * (score(10, 11, true) + score(11, 10, true));
        r.rev_cut_b = 0.5 * (score(2, 0, true) + score(5, 3, true));
        double valid_raw = 0.5 * (score(0, 2, true) + score(3, 5, true));
        r.nontrans_margin_cut_b = valid_raw - std::max({r.conv_cut_b, r.div_cut_b, r.rev_cut_b});
        return r;
    };

    std::vector<ConvBaselineRes> out;
    // 1. Explicit 2-hop propagation (collapses to 0 under CUT_B)
    {
        std::array<std::array<double, K>, K> M{};
        for (const auto& pr : premises) M[pr.first][pr.second] = 1.0;
        auto r = eval_matrix(M, true);
        r.name = "Explicit_2Hop";
        out.push_back(r);
    }
    // 2. Static Hebbian (symmetric, no idle dynamics)
    {
        std::array<std::array<double, K>, K> M{};
        for (const auto& pr : premises) { M[pr.first][pr.second] = 1.0; M[pr.second][pr.first] = 1.0; }
        auto r = eval_matrix(M, false);
        r.name = "Static_Hebbian";
        out.push_back(r);
    }
    // 3. Leaky Integrator (exponential trace decay=0.992 over interleaved stream, no replay)
    {
        std::array<std::array<double, K>, K> M{};
        std::array<double, K> z{};
        const double dec = 0.992;
        for (int ep = 0; ep < 6; ++ep) {
            for (const auto& pr : premises) {
                for (int t = 0; t < 14; ++t) { for (int k = 0; k < K; ++k) z[k] *= dec; z[pr.first] += 0.25; }
                for (int t = 0; t < 2; ++t) { for (int k = 0; k < K; ++k) z[k] *= dec; }
                for (int t = 0; t < 14; ++t) {
                    for (int k = 0; k < K; ++k) { z[k] *= dec; M[k][pr.second] += 0.01 * z[k]; }
                    z[pr.second] += 0.25;
                }
                for (int t = 0; t < 80; ++t) for (int k = 0; k < K; ++k) z[k] *= dec;
            }
        }
        auto r = eval_matrix(M, false);
        r.name = "Leaky_Integrator";
        out.push_back(r);
    }
    return out;
}

} // namespace exp0012

int main(int argc, char** argv) {
    using namespace exp0012;
    auto t0 = std::chrono::steady_clock::now();
    std::string out_path = "runs/so05_disc/bridge1_baseline.json";
    bool run_t1 = true;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--t2") run_t1 = false;
        else out_path = a;
    }

    PersistentPool pool(8);
    std::vector<uint64_t> seeds = {99701, 99702, 99703, 99704};

    std::ofstream jf(out_path);
    jf << "{\n";

    if (run_t1) {
        // Track 1: SO04_DualComp_P2 & SO04_F12_Quiet CUT_B check
        std::printf("=== TRACK 1: SO-04 Fixed-Role CUT_B Diagnostic (N=16384, n=2) ===\n");
        std::vector<So04F12Config> t1_cfgs;
        {
            auto c = make_f12_default("SO04_DualComp_P2");
            c.use_nov_gate_fast = false;
            t1_cfgs.push_back(c);
        }
        {
            auto c = make_f12_default("SO04_F12_Quiet");
            c.use_nov_gate_fast = true;
            t1_cfgs.push_back(c);
        }

        jf << "  \"track1\": [\n";
        bool first_t1 = true;
        for (const auto& cfg : t1_cfgs) {
            for (uint64_t s : seeds) {
                Track1Arm a_no, a_int, a_pas;
                bool ok = run_track1_f12_cutb(s, cfg, pool, a_no, a_int, a_pas);
                std::printf("  %-18s seed=%llu ok=%d | NO_IDLE ua=%.4f cutB=%.4f | INTACT ua=%.4f cutB=%.4f (w_xz=%.4f w_xw=%.4f) | PAS ua=%.4f cutB=%.4f\n",
                            cfg.name.c_str(), (unsigned long long)s, ok ? 1 : 0,
                            a_no.ua_intact, a_no.ua_cut_b, a_int.ua_intact, a_int.ua_cut_b, a_int.w_xz, a_int.w_xw, a_pas.ua_intact, a_pas.ua_cut_b);
                if (!first_t1) jf << ",\n";
                first_t1 = false;
                jf << "    {\"model\":\"" << cfg.name << "\",\"seed\":" << s << ",\"ok\":" << (ok ? "true" : "false")
                   << ",\"no_idle\":{\"ua\":" << a_no.ua_intact << ",\"ua_cut_b\":" << a_no.ua_cut_b << "}"
                   << ",\"intact\":{\"ua\":" << a_int.ua_intact << ",\"ua_cut_b\":" << a_int.ua_cut_b << ",\"w_xz\":" << a_int.w_xz << ",\"w_xw\":" << a_int.w_xw << "}"
                   << ",\"passive\":{\"ua\":" << a_pas.ua_intact << ",\"ua_cut_b\":" << a_pas.ua_cut_b << "}}";
            }
        }
        jf << "\n  ],\n";
    }

    // Track 2: SO04_Fluid_Unified K=12 + candidate upgrades
    std::printf("\n=== TRACK 2: Distributed Fluid K=12 Relational Synthesis (N=16384, n=2) ===\n");
    struct VariantPair { So04FluidConfig cfg; Bridge1FluidMods mods; int epochs; uint32_t cue_dur; uint32_t gap_dur; };
    std::vector<VariantPair> variants;
    {
        So04FluidConfig fc = so04_fluid_unified_config();
        Bridge1FluidMods m;
        m.name = "SO04_Fluid_Unified_Ortho";
        m.ortho_sa = true;
        variants.push_back({fc, m, 3, 12, 0});
    }
    {
        So04FluidConfig fc = so04_fluid_unified_config();
        fc.k_sa_to_a = 12;
        fc.k_rec_a = 64;
        fc.sens_gain = 2.10f;
        fc.w_max = 0.55f;
        fc.e_act_th = 0.10f;
        fc.post_plast_th = 0.135f;
        Bridge1FluidMods m;
        m.name = "SO05_Fluid_Bridge1_v10";
        m.ortho_sa = true;
        m.asym_coact_override = 0.10f;
        m.e_fast_decay_override = 0.978f;
        m.eta_fast_override = 0.65f;
        m.eta_slow_override = 0.25f;
        m.w_budget_override = 2.20f;
        m.rec_drive_override = 2.20f;
        m.endo_bg_override = 0.65f;
        m.use_ltd_anti = false;
        m.use_replay_wta = false;
        variants.push_back({fc, m, 6, 14, 2});
    }

    jf << "  \"track2\": [\n";
    bool first_t2 = true;
    for (const auto& vp : variants) {
        const auto& fcfg = vp.cfg;
        const auto& mods = vp.mods;
        for (uint64_t s : seeds) {
            FluidK12Workspace trained = train_fluid_k12(fcfg, mods, pool, s, vp.epochs, vp.cue_dur, vp.gap_dur);
            auto r_no  = run_track2_arm(trained, mods, pool, "NO_IDLE",         0,   So04FluidIntervention::NONE, false);
            auto r_pas = run_track2_arm(trained, mods, pool, "ELAPSED_PASSIVE", 600, So04FluidIntervention::CUT_BG_A, true);
            auto r_shm = run_track2_arm(trained, mods, pool, "SHAM_IDLE",       600, So04FluidIntervention::CUT_INTER_A, false);
            auto r_int = run_track2_arm(trained, mods, pool, "INTACT_IDLE",     600, So04FluidIntervention::NONE, false);

            for (const auto& r : {r_no, r_pas, r_shm, r_int}) {
                std::printf("  %-24s seed=%llu %-15s | 1hop=%.4f trans=%.4f cutB=%.4f | conv=%.4f div=%.4f rev=%.4f nt=%.4f | wAB=%.4f wAC=%.4f wF=%.4f wCA=%.4f | pa=%.4f sw=%llu\n",
                            mods.name.c_str(), (unsigned long long)s, r.arm.c_str(),
                            r.one_hop, r.trans_intact, r.trans_cut_b, r.conv_confound_cut_b, r.div_confound_cut_b, r.rev_confound_cut_b,
                            r.nontrans_margin_cut_b, r.w_ab, r.w_ac, r.w_afoil, r.w_ca, r.idle_mean_pa, (unsigned long long)r.idle_sensory_writes);
                if (!first_t2) jf << ",\n";
                first_t2 = false;
                jf << "    {\"model\":\"" << mods.name << "\",\"seed\":" << s << ",\"arm\":\"" << r.arm << "\""
                   << ",\"one_hop\":" << r.one_hop
                   << ",\"trans_intact\":" << r.trans_intact << ",\"trans_cut_b\":" << r.trans_cut_b
                   << ",\"conv_cut_b\":" << r.conv_confound_cut_b << ",\"div_cut_b\":" << r.div_confound_cut_b
                   << ",\"rev_cut_b\":" << r.rev_confound_cut_b << ",\"nontrans_margin_cut_b\":" << r.nontrans_margin_cut_b
                   << ",\"w_ab\":" << r.w_ab << ",\"w_ac\":" << r.w_ac << ",\"w_afoil\":" << r.w_afoil << ",\"w_ca\":" << r.w_ca
                   << ",\"idle_mean_pa\":" << r.idle_mean_pa << ",\"idle_sw\":" << r.idle_sensory_writes << "}";
            }
        }
    }
    auto baselines = run_conventional_baselines();
    std::printf("\n=== CONVENTIONAL BASELINES (K=12) ===\n");
    jf << "\n  ],\n  \"baselines\": [\n";
    for (size_t i = 0; i < baselines.size(); ++i) {
        const auto& b = baselines[i];
        std::printf("  %-18s | trans=%.4f cutB=%.4f | conv=%.4f div=%.4f rev=%.4f nt=%.4f\n",
                    b.name.c_str(), b.trans_intact, b.trans_cut_b, b.conv_cut_b, b.div_cut_b, b.rev_cut_b, b.nontrans_margin_cut_b);
        if (i > 0) jf << ",\n";
        jf << "    {\"model\":\"" << b.name << "\",\"trans_intact\":" << b.trans_intact
           << ",\"trans_cut_b\":" << b.trans_cut_b << ",\"conv_cut_b\":" << b.conv_cut_b
           << ",\"div_cut_b\":" << b.div_cut_b << ",\"rev_cut_b\":" << b.rev_cut_b
           << ",\"nontrans_margin_cut_b\":" << b.nontrans_margin_cut_b << "}";
    }
    auto t1 = std::chrono::steady_clock::now();
    double sec = std::chrono::duration<double>(t1 - t0).count();
    jf << "\n  ],\n  \"elapsed_sec\": " << sec << "\n}\n";
    jf.close();
    std::printf("\nDone in %.2f s -> %s\n", sec, out_path.c_str());
    return 0;
}
