// ============================================================================
// SO-18 Reference Vivarium Runtime: SC12_RECIPROCAL_CONTINUUM
// ============================================================================
// Wraps sc12::ReciprocalContinuum WITHOUT altering its mathematical dynamics.
// Adds:
//   - Complete 100% state serialization (fixing SO-12 cfg + last_* omissions)
//   - Continuous non-resetting multi-regime developmental world stream (d_in=48)
//   - Atomic checkpointing (write -> fsync -> rename .bin + .manifest.json)
//   - Sparse read-only telemetry (telemetry.jsonl)
//   - Non-blocking command polling (commands/*.cmd.json -> acks/*.ack.json)
//   - Full verify-parity, test-recovery, and qualify modes
// ============================================================================

#include "sc12_reciprocal_continuum.hpp"
#include "so18_vivarium_common.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace sc12;
using namespace so18viv;

void cap_row_norms_sc12(std::vector<float>& w, int rows, int cols, float max_norm) {
    float max2 = max_norm * max_norm;
    for (int r = 0; r < rows; ++r) {
        float n2 = 0.0f;
        const int base = r * cols;
        for (int c = 0; c < cols; ++c) n2 += w[base + c] * w[base + c];
        if (n2 > max2) {
            float scale = max_norm / std::sqrt(n2);
            for (int c = 0; c < cols; ++c) w[base + c] *= scale;
        }
    }
}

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

struct WorldStateSC12 {
    uint64_t world_seed = 0;
    int d_in = 48;
    Rng64 env_rng;

    // Pattern bank (orthogonalized structured patterns)
    std::vector<float> x_fam_pos;
    std::vector<float> x_fam_neg;
    std::vector<float> x_assoc;
    std::vector<float> x_bridge;
    std::vector<float> x_rev_a;
    std::vector<float> x_rev_b;
    std::vector<float> x_dist;
    std::vector<float> x_novel_pos;
    std::vector<float> x_novel_neg;

    // Continuous world cursor (zero resets!)
    int32_t regime_idx = 0;       // 0=familiar_assoc, 1=quiet, 2=reversal, 3=novel, 4=probe
    int32_t regime_tick = 0;
    int32_t sub_idx = 0;
    int32_t rev_sign = 1;
    int32_t novel_epoch = 0;

    // Experiential counters
    int64_t exper_ticks = 0;
    int64_t stim_ticks = 0;
    int64_t quiet_ticks = 0;
    int64_t reversal_count = 0;
    int64_t probe_count = 0;

    // Steerable fork parameters
    float noise_sd = 0.02f;
    float quiet_prob = 0.0f;
    std::string regime_override; // "", "quiet", "reversal", "familiar", "novel"
    std::string sc12_variant = "default"; // "default" | "single_scale" | "bounded_wmat"

    // Embedded non-resetting probe accumulators & latest metrics
    float probe_acc = 0.0f;
    int32_t probe_acc_cnt = 0;
    float probe_fam_pos = 0.0f;
    float probe_fam_neg = 0.0f;
    float probe_rev_a = 0.0f;
    float probe_rev_b = 0.0f;
    float probe_dist = 0.0f;

    float last_fam_val_gap = 0.0f;
    float last_rev_val_gap = 0.0f;
    float last_dist_abs_val = 0.0f;

    // Quiet regime rolling accumulators
    double quiet_rest_acc = 0.0;
    double silent_coll_acc = 0.0;
    int32_t quiet_win_ticks = 0;
    float last_quiet_rest_frac = 0.0f;
    float last_silent_coll_mean = 0.0f;

    void init(uint64_t seed, int din) {
        world_seed = seed;
        d_in = din;
        env_rng = Rng64(seed ^ 0xA5A5F00D12345678ULL);

        std::vector<std::vector<float>> basis;
        auto next_orth = [&]() {
            auto v = make_unit_vec(env_rng, d_in);
            orthogonalize_against(v, basis);
            basis.push_back(v);
            return v;
        };
        x_fam_pos = next_orth();
        x_fam_neg = next_orth();
        x_assoc   = next_orth();
        x_bridge  = next_orth();
        x_rev_a   = next_orth();
        x_rev_b   = next_orth();
        x_dist    = next_orth();
        x_novel_pos = next_orth();
        x_novel_neg = next_orth();

        regime_idx = 0;
        regime_tick = 0;
        sub_idx = 0;
        rev_sign = 1;
        novel_epoch = 0;

        exper_ticks = 0;
        stim_ticks = 0;
        quiet_ticks = 0;
        reversal_count = 0;
        probe_count = 0;

        noise_sd = 0.02f;
        quiet_prob = 0.0f;
        regime_override.clear();
        // note: sc12_variant is set by FullStateSC12::init

        probe_acc = 0.0f;
        probe_acc_cnt = 0;
        probe_fam_pos = probe_fam_neg = probe_rev_a = probe_rev_b = probe_dist = 0.0f;
        last_fam_val_gap = last_rev_val_gap = last_dist_abs_val = 0.0f;

        quiet_rest_acc = 0.0;
        silent_coll_acc = 0.0;
        quiet_win_ticks = 0;
        last_quiet_rest_frac = 0.0f;
        last_silent_coll_mean = 0.0f;
    }

    std::string current_regime_name() const {
        if (!regime_override.empty()) return "override_" + regime_override;
        switch (regime_idx) {
            case 0: return "familiar_assoc";
            case 1: return "quiet_consolidation";
            case 2: return "contingency_reversal";
            case 3: return "novel_structured";
            case 4: return "embedded_probe";
            default: return "unknown";
        }
    }

    void refresh_novel_patterns() {
        novel_epoch++;
        std::vector<std::vector<float>> basis = {
            x_fam_pos, x_fam_neg, x_assoc, x_bridge, x_rev_a, x_rev_b, x_dist
        };
        x_novel_pos = make_unit_vec(env_rng, d_in);
        orthogonalize_against(x_novel_pos, basis);
        basis.push_back(x_novel_pos);
        x_novel_neg = make_unit_vec(env_rng, d_in);
        orthogonalize_against(x_novel_neg, basis);
    }

    void add_jitter(const std::vector<float>& base, std::vector<float>& out) {
        out.resize(d_in);
        float scale = noise_sd / std::sqrt(static_cast<float>(d_in));
        for (int k = 0; k < d_in; ++k) {
            out[k] = base[k] + scale * env_rng.normal();
        }
    }

    // Advance one tick of the continuous non-resetting world stream
    StepOutcome step_world(ReciprocalContinuum& sc) {
        std::vector<float> buf;
        const float* ext_ptr = nullptr;
        float valence = 0.0f;
        bool is_probe_window = false;
        int probe_slot = -1;
        int probe_subtick = -1;

        int eff_regime = regime_idx;
        if (regime_override == "familiar") eff_regime = 0;
        else if (regime_override == "quiet") eff_regime = 1;
        else if (regime_override == "reversal") eff_regime = 2;
        else if (regime_override == "novel") eff_regime = 3;

        if (eff_regime == 0) {
            // Regime 0: familiar_assoc (600 ticks per cycle)
            int cyc = regime_tick % 120;
            if (cyc < 12) {
                add_jitter(x_fam_pos, buf); ext_ptr = buf.data(); valence = +1.0f;
            } else if (cyc >= 30 && cyc < 42) {
                add_jitter(x_fam_neg, buf); ext_ptr = buf.data(); valence = -1.0f;
            } else if (cyc >= 60 && cyc < 70) {
                add_jitter(x_assoc, buf); ext_ptr = buf.data(); valence = 0.0f;
            } else if (cyc >= 70 && cyc < 80) {
                add_jitter(x_bridge, buf); ext_ptr = buf.data(); valence = +0.75f;
            } else if (cyc >= 96 && cyc < 106 && ((regime_tick / 120) % 2 == 0)) {
                add_jitter(x_dist, buf); ext_ptr = buf.data(); valence = 0.0f;
            }
        } else if (eff_regime == 1) {
            // Regime 1: quiet_consolidation (500 ticks)
            if (regime_override.empty() && regime_tick < 12) {
                add_jitter(x_assoc, buf); ext_ptr = buf.data(); valence = 0.0f;
            } else {
                ext_ptr = nullptr;
                valence = 0.0f;
            }
        } else if (eff_regime == 2) {
            // Regime 2: contingency_reversal (600 ticks)
            int cyc = regime_tick % 90;
            if (cyc < 12) {
                add_jitter(x_rev_a, buf); ext_ptr = buf.data(); valence = 1.0f * static_cast<float>(rev_sign);
            } else if (cyc >= 30 && cyc < 42) {
                add_jitter(x_rev_b, buf); ext_ptr = buf.data(); valence = -1.0f * static_cast<float>(rev_sign);
            } else if (cyc >= 60 && cyc < 70 && ((regime_tick / 90) % 3 == 0)) {
                add_jitter(x_dist, buf); ext_ptr = buf.data(); valence = 0.0f;
            }
        } else if (eff_regime == 3) {
            // Regime 3: novel_structured (500 ticks)
            int cyc = regime_tick % 90;
            if (cyc < 12) {
                add_jitter(x_novel_pos, buf); ext_ptr = buf.data(); valence = +0.85f;
            } else if (cyc >= 30 && cyc < 42) {
                add_jitter(x_novel_neg, buf); ext_ptr = buf.data(); valence = -0.85f;
            } else if (cyc >= 60 && cyc < 70) {
                add_jitter(x_dist, buf); ext_ptr = buf.data(); valence = 0.0f;
            }
        } else if (eff_regime == 4) {
            // Regime 4: embedded_probe (200 ticks, neutral valence=0.0f, NO reset!)
            is_probe_window = true;
            if (regime_tick >= 40 && regime_tick < 50) {
                ext_ptr = x_fam_pos.data(); probe_slot = 0; probe_subtick = regime_tick - 40;
            } else if (regime_tick >= 80 && regime_tick < 90) {
                ext_ptr = x_fam_neg.data(); probe_slot = 1; probe_subtick = regime_tick - 80;
            } else if (regime_tick >= 120 && regime_tick < 130) {
                ext_ptr = x_rev_a.data(); probe_slot = 2; probe_subtick = regime_tick - 120;
            } else if (regime_tick >= 160 && regime_tick < 170) {
                ext_ptr = x_rev_b.data(); probe_slot = 3; probe_subtick = regime_tick - 160;
            } else if (regime_tick >= 190 && regime_tick < 200) {
                ext_ptr = x_dist.data(); probe_slot = 4; probe_subtick = regime_tick - 190;
            }
        }

        if (ext_ptr != nullptr && !is_probe_window && quiet_prob > 0.0f) {
            if (env_rng.uniform() < quiet_prob) {
                ext_ptr = nullptr;
                valence = 0.0f;
            }
        }

        StepOutcome out = sc.step(ext_ptr, valence, nullptr, false);
        if (sc12_variant == "bounded_wmat") {
            // SC12_v2 bounded_wmat: preserves two_pool_protect=true while enforcing a sub-critical
            // row-norm bound on w_dd_mat (0.35f vs default 0.95f) so mature D<->D does not lock into
            // a self-sustaining reverberatory plateau.
            cap_row_norms_sc12(sc.w_dd_mat, sc.nd, sc.nd, 0.35f);
        }

        exper_ticks++;
        if (ext_ptr != nullptr) stim_ticks++;
        else quiet_ticks++;

        if (eff_regime == 1 && ext_ptr == nullptr) {
            quiet_win_ticks++;
            quiet_rest_acc += static_cast<double>(out.quiet_flag);
            silent_coll_acc += static_cast<double>(out.collision_energy);
            if ((quiet_win_ticks % 100 == 0) || (regime_override.empty() && regime_tick == 499)) {
                last_quiet_rest_frac = static_cast<float>(quiet_rest_acc / std::max(1, quiet_win_ticks));
                last_silent_coll_mean = static_cast<float>(silent_coll_acc / std::max(1, quiet_win_ticks));
            }
        }

        if (is_probe_window && probe_slot >= 0) {
            if (probe_subtick == 0) {
                probe_acc = 0.0f;
                probe_acc_cnt = 0;
            }
            if (probe_subtick >= 2 && probe_subtick <= 8) {
                probe_acc += sc.deep_valence_readout();
                probe_acc_cnt++;
            }
            if (probe_subtick == 9 && probe_acc_cnt > 0) {
                float mean_v = probe_acc / static_cast<float>(probe_acc_cnt);
                if (probe_slot == 0) probe_fam_pos = mean_v;
                else if (probe_slot == 1) probe_fam_neg = mean_v;
                else if (probe_slot == 2) probe_rev_a = mean_v;
                else if (probe_slot == 3) probe_rev_b = mean_v;
                else if (probe_slot == 4) {
                    probe_dist = mean_v;
                    last_fam_val_gap = probe_fam_pos - probe_fam_neg;
                    last_rev_val_gap = (probe_rev_a - probe_rev_b) * static_cast<float>(rev_sign);
                    last_dist_abs_val = std::fabs(probe_dist);
                    probe_count++;
                }
            }
        }

        // Advance regime cursor
        regime_tick++;
        if (regime_override.empty()) {
            int dur = 600;
            if (regime_idx == 1) dur = 500;
            else if (regime_idx == 2) dur = 600;
            else if (regime_idx == 3) dur = 500;
            else if (regime_idx == 4) dur = 200;

            if (regime_tick >= dur) {
                regime_tick = 0;
                regime_idx = (regime_idx + 1) % 5;
                if (regime_idx == 1) {
                    quiet_rest_acc = 0.0;
                    silent_coll_acc = 0.0;
                    quiet_win_ticks = 0;
                } else if (regime_idx == 2) {
                    rev_sign = -rev_sign;
                    reversal_count++;
                } else if (regime_idx == 3) {
                    refresh_novel_patterns();
                }
            }
        }
        return out;
    }

    void serialize(ByteWriter& w) const {
        w.write_pod(world_seed);
        w.write_pod(d_in);
        w.write_pod(env_rng.s);
        w.write_vec(x_fam_pos);
        w.write_vec(x_fam_neg);
        w.write_vec(x_assoc);
        w.write_vec(x_bridge);
        w.write_vec(x_rev_a);
        w.write_vec(x_rev_b);
        w.write_vec(x_dist);
        w.write_vec(x_novel_pos);
        w.write_vec(x_novel_neg);
        w.write_pod(regime_idx);
        w.write_pod(regime_tick);
        w.write_pod(sub_idx);
        w.write_pod(rev_sign);
        w.write_pod(novel_epoch);
        w.write_pod(exper_ticks);
        w.write_pod(stim_ticks);
        w.write_pod(quiet_ticks);
        w.write_pod(reversal_count);
        w.write_pod(probe_count);
        w.write_pod(noise_sd);
        w.write_pod(quiet_prob);
        w.write_str(regime_override);
        w.write_str(sc12_variant);
        w.write_pod(probe_acc);
        w.write_pod(probe_acc_cnt);
        w.write_pod(probe_fam_pos);
        w.write_pod(probe_fam_neg);
        w.write_pod(probe_rev_a);
        w.write_pod(probe_rev_b);
        w.write_pod(probe_dist);
        w.write_pod(last_fam_val_gap);
        w.write_pod(last_rev_val_gap);
        w.write_pod(last_dist_abs_val);
        w.write_pod(quiet_rest_acc);
        w.write_pod(silent_coll_acc);
        w.write_pod(quiet_win_ticks);
        w.write_pod(last_quiet_rest_frac);
        w.write_pod(last_silent_coll_mean);
    }

    void deserialize(ByteReader& r) {
        r.read_pod(world_seed);
        r.read_pod(d_in);
        r.read_pod(env_rng.s);
        r.read_vec(x_fam_pos);
        r.read_vec(x_fam_neg);
        r.read_vec(x_assoc);
        r.read_vec(x_bridge);
        r.read_vec(x_rev_a);
        r.read_vec(x_rev_b);
        r.read_vec(x_dist);
        r.read_vec(x_novel_pos);
        r.read_vec(x_novel_neg);
        r.read_pod(regime_idx);
        r.read_pod(regime_tick);
        r.read_pod(sub_idx);
        r.read_pod(rev_sign);
        r.read_pod(novel_epoch);
        r.read_pod(exper_ticks);
        r.read_pod(stim_ticks);
        r.read_pod(quiet_ticks);
        r.read_pod(reversal_count);
        r.read_pod(probe_count);
        r.read_pod(noise_sd);
        r.read_pod(quiet_prob);
        regime_override = r.read_str();
        sc12_variant = r.read_str();
        r.read_pod(probe_acc);
        r.read_pod(probe_acc_cnt);
        r.read_pod(probe_fam_pos);
        r.read_pod(probe_fam_neg);
        r.read_pod(probe_rev_a);
        r.read_pod(probe_rev_b);
        r.read_pod(probe_dist);
        r.read_pod(last_fam_val_gap);
        r.read_pod(last_rev_val_gap);
        r.read_pod(last_dist_abs_val);
        r.read_pod(quiet_rest_acc);
        r.read_pod(silent_coll_acc);
        r.read_pod(quiet_win_ticks);
        r.read_pod(last_quiet_rest_frac);
        r.read_pod(last_silent_coll_mean);
    }
};

// Complete 100% serializer for ReciprocalContinuum (closes all SO-12 omissions!)
void serialize_sc12_full(ByteWriter& w, const ReciprocalContinuum& sc) {
    // 1. Complete ContinuumConfig
    w.write_pod(sc.cfg.d_in);
    w.write_pod(sc.cfg.s_side);
    w.write_pod(sc.cfg.d_side);
    w.write_pod(sc.cfg.tau_s_e);
    w.write_pod(sc.cfg.tau_s_i);
    w.write_pod(sc.cfg.tau_d_e);
    w.write_pod(sc.cfg.tau_d_i);
    w.write_pod(sc.cfg.tau_nmda);
    w.write_pod(sc.cfg.tau_adapt_s);
    w.write_pod(sc.cfg.tau_adapt_d);
    w.write_pod(sc.cfg.enable_s_to_d);
    w.write_pod(sc.cfg.enable_d_to_s);
    w.write_pod(sc.cfg.sham_noise_d_to_s);
    w.write_pod(sc.cfg.use_global_kwta);
    w.write_pod(sc.cfg.enable_silent_plast);
    w.write_pod(sc.cfg.enable_mood);
    w.write_pod(sc.cfg.enable_ne_gain);
    w.write_pod(sc.cfg.enable_efference);
    w.write_pod(sc.cfg.two_pool_protect);
    w.write_pod(sc.cfg.g_sd);
    w.write_pod(sc.cfg.g_ds);
    w.write_pod(sc.cfg.g_dd);
    w.write_pod(sc.cfg.g_ss);
    w.write_pod(sc.cfg.g_ei_s);
    w.write_pod(sc.cfg.g_ei_d);
    w.write_pod(sc.cfg.adapt_gain_s);
    w.write_pod(sc.cfg.adapt_gain_d);
    w.write_pod(sc.cfg.spontaneous_noise);
    w.write_pod(sc.cfg.lr_in_plast);
    w.write_pod(sc.cfg.lr_sd_plast);
    w.write_pod(sc.cfg.lr_ds_plast);
    w.write_pod(sc.cfg.lr_dd_plast);
    w.write_pod(sc.cfg.tag_decay);
    w.write_pod(sc.cfg.stc_capture_rate);
    w.write_pod(sc.cfg.mat_consolidate_rate);
    w.write_pod(sc.cfg.plast_decay);
    w.write_pod(sc.cfg.w_max_plast);
    w.write_pod(sc.cfg.w_max_mat);
    w.write_pod(sc.cfg.tau_ne);
    w.write_pod(sc.cfg.tau_da);
    w.write_pod(sc.cfg.tau_mood_val);
    w.write_pod(sc.cfg.tau_mood_int);
    w.write_pod(sc.cfg.tau_eff);

    // 2. Dimensions, tick, rng
    w.write_pod(sc.ns);
    w.write_pod(sc.nis);
    w.write_pod(sc.nd);
    w.write_pod(sc.nid);
    w.write_pod(sc.tick);
    w.write_pod(sc.rng.s);

    // 3. Neural activities & intrinsic states
    w.write_vec(sc.a_s);
    w.write_vec(sc.i_s);
    w.write_vec(sc.b_s);
    w.write_vec(sc.pred_s);
    w.write_vec(sc.a_d);
    w.write_vec(sc.i_d);
    w.write_vec(sc.b_d);
    w.write_vec(sc.nmda_d);
    w.write_vec(sc.e_expr);
    w.write_vec(sc.val_tag_d);

    // 4. Two-pool weights & tags
    w.write_vec(sc.w_in_mat);
    w.write_vec(sc.w_in_plast);
    w.write_vec(sc.w_sd_mat);
    w.write_vec(sc.w_sd_plast);
    w.write_vec(sc.tag_sd);
    w.write_vec(sc.w_ds_mat);
    w.write_vec(sc.w_ds_plast);
    w.write_vec(sc.tag_ds);
    w.write_vec(sc.w_dd_mat);
    w.write_vec(sc.w_dd_plast);
    w.write_vec(sc.tag_dd);

    // 5. Neuromodulators & running diagnostics (including previously omitted last_*!)
    w.write_pod(sc.nu_ne);
    w.write_pod(sc.nu_da);
    w.write_pod(sc.mu_val);
    w.write_pod(sc.mu_int);
    w.write_pod(sc.recent_pe_ema);
    w.write_pod(sc.prev_pe_ema);
    w.write_pod(sc.satiation);
    w.write_pod(sc.last_collision_energy);
    w.write_pod(sc.last_cross_coherence);
    w.write_pod(sc.last_pred_error);
}

void deserialize_sc12_full(ByteReader& r, ReciprocalContinuum& sc) {
    r.read_pod(sc.cfg.d_in);
    r.read_pod(sc.cfg.s_side);
    r.read_pod(sc.cfg.d_side);
    r.read_pod(sc.cfg.tau_s_e);
    r.read_pod(sc.cfg.tau_s_i);
    r.read_pod(sc.cfg.tau_d_e);
    r.read_pod(sc.cfg.tau_d_i);
    r.read_pod(sc.cfg.tau_nmda);
    r.read_pod(sc.cfg.tau_adapt_s);
    r.read_pod(sc.cfg.tau_adapt_d);
    r.read_pod(sc.cfg.enable_s_to_d);
    r.read_pod(sc.cfg.enable_d_to_s);
    r.read_pod(sc.cfg.sham_noise_d_to_s);
    r.read_pod(sc.cfg.use_global_kwta);
    r.read_pod(sc.cfg.enable_silent_plast);
    r.read_pod(sc.cfg.enable_mood);
    r.read_pod(sc.cfg.enable_ne_gain);
    r.read_pod(sc.cfg.enable_efference);
    r.read_pod(sc.cfg.two_pool_protect);
    r.read_pod(sc.cfg.g_sd);
    r.read_pod(sc.cfg.g_ds);
    r.read_pod(sc.cfg.g_dd);
    r.read_pod(sc.cfg.g_ss);
    r.read_pod(sc.cfg.g_ei_s);
    r.read_pod(sc.cfg.g_ei_d);
    r.read_pod(sc.cfg.adapt_gain_s);
    r.read_pod(sc.cfg.adapt_gain_d);
    r.read_pod(sc.cfg.spontaneous_noise);
    r.read_pod(sc.cfg.lr_in_plast);
    r.read_pod(sc.cfg.lr_sd_plast);
    r.read_pod(sc.cfg.lr_ds_plast);
    r.read_pod(sc.cfg.lr_dd_plast);
    r.read_pod(sc.cfg.tag_decay);
    r.read_pod(sc.cfg.stc_capture_rate);
    r.read_pod(sc.cfg.mat_consolidate_rate);
    r.read_pod(sc.cfg.plast_decay);
    r.read_pod(sc.cfg.w_max_plast);
    r.read_pod(sc.cfg.w_max_mat);
    r.read_pod(sc.cfg.tau_ne);
    r.read_pod(sc.cfg.tau_da);
    r.read_pod(sc.cfg.tau_mood_val);
    r.read_pod(sc.cfg.tau_mood_int);
    r.read_pod(sc.cfg.tau_eff);

    r.read_pod(sc.ns);
    r.read_pod(sc.nis);
    r.read_pod(sc.nd);
    r.read_pod(sc.nid);
    r.read_pod(sc.tick);
    r.read_pod(sc.rng.s);

    r.read_vec(sc.a_s);
    r.read_vec(sc.i_s);
    r.read_vec(sc.b_s);
    r.read_vec(sc.pred_s);
    r.read_vec(sc.a_d);
    r.read_vec(sc.i_d);
    r.read_vec(sc.b_d);
    r.read_vec(sc.nmda_d);
    r.read_vec(sc.e_expr);
    r.read_vec(sc.val_tag_d);

    r.read_vec(sc.w_in_mat);
    r.read_vec(sc.w_in_plast);
    r.read_vec(sc.w_sd_mat);
    r.read_vec(sc.w_sd_plast);
    r.read_vec(sc.tag_sd);
    r.read_vec(sc.w_ds_mat);
    r.read_vec(sc.w_ds_plast);
    r.read_vec(sc.tag_ds);
    r.read_vec(sc.w_dd_mat);
    r.read_vec(sc.w_dd_plast);
    r.read_vec(sc.tag_dd);

    r.read_pod(sc.nu_ne);
    r.read_pod(sc.nu_da);
    r.read_pod(sc.mu_val);
    r.read_pod(sc.mu_int);
    r.read_pod(sc.recent_pe_ema);
    r.read_pod(sc.prev_pe_ema);
    r.read_pod(sc.satiation);
    r.read_pod(sc.last_collision_energy);
    r.read_pod(sc.last_cross_coherence);
    r.read_pod(sc.last_pred_error);

    // Rebuild deterministic local E/I topology for s_side/d_side
    ReciprocalContinuum::build_local_ei_topology(sc.cfg.s_side, sc.s_e2i, sc.s_i2e, &sc.s_e2e);
    ReciprocalContinuum::build_local_ei_topology(sc.cfg.d_side, sc.d_e2i, sc.d_i2e, nullptr);
}

struct FullStateSC12 {
    uint64_t seed = 228001;
    ReciprocalContinuum sc;
    WorldStateSC12 world;
    std::set<std::string> processed_cmd_ids;

    void init(uint64_t s, const std::string& variant = "default") {
        seed = s;
        ContinuumConfig cfg; // Exact SO-12 validated default parameters
        if (variant == "single_scale") {
            cfg.two_pool_protect = false;
        }
        sc.init(cfg, seed);
        world.init(seed, cfg.d_in);
        world.sc12_variant = variant;
        processed_cmd_ids.clear();
    }

    std::vector<uint8_t> serialize_payload() const {
        ByteWriter w;
        w.write_pod(seed);
        serialize_sc12_full(w, sc);
        world.serialize(w);
        w.write_str_set(processed_cmd_ids);
        return std::move(w.buf);
    }

    void deserialize_payload(const std::vector<uint8_t>& payload) {
        ByteReader r(payload.data(), payload.size());
        r.read_pod(seed);
        deserialize_sc12_full(r, sc);
        world.deserialize(r);
        r.read_str_set(processed_cmd_ids);
        if (r.remaining() != 0) {
            throw std::runtime_error("Checkpoint rejected: trailing unparsed payload bytes");
        }
        if (!sc.check_finite()) {
            throw std::runtime_error("Checkpoint rejected: non-finite state values");
        }
    }

    std::string compute_rng_sha256() const {
        uint64_t rngs[2] = {sc.rng.s, world.env_rng.s};
        return Sha256::hash_hex(reinterpret_cast<const uint8_t*>(rngs), sizeof(rngs));
    }

    std::string compute_envelope_sha256() const {
        auto env = wrap_checkpoint_envelope(SC18_SUBSTRATE_SC12, serialize_payload());
        return Sha256::hash_hex(env.data(), env.size());
    }
};

double compute_sc12_weight_norm(const ReciprocalContinuum& sc) {
    double s2 = 0.0;
    auto acc = [&](const std::vector<float>& v) {
        for (float x : v) s2 += static_cast<double>(x) * x;
    };
    acc(sc.w_in_mat); acc(sc.w_in_plast);
    acc(sc.w_sd_mat); acc(sc.w_sd_plast);
    acc(sc.w_ds_mat); acc(sc.w_ds_plast);
    acc(sc.w_dd_mat); acc(sc.w_dd_plast);
    return std::sqrt(s2);
}

double compute_sc12_max_abs_act(const ReciprocalContinuum& sc) {
    float mx = 0.0f;
    for (float x : sc.a_s) mx = std::max(mx, std::fabs(x));
    for (float x : sc.a_d) mx = std::max(mx, std::fabs(x));
    return static_cast<double>(mx);
}

std::string format_telemetry_line(
    const FullStateSC12& st,
    const StepOutcome& o,
    double active_sec,
    double wall_sec,
    int pending_cmds,
    const std::string& last_ckpt_id
) {
    double quiet_frac = (st.world.exper_ticks > 0)
        ? (static_cast<double>(st.world.quiet_ticks) / static_cast<double>(st.world.exper_ticks))
        : 0.0;
    double mean_act = 0.5 * (static_cast<double>(o.s_mean_act) + static_cast<double>(o.d_mean_act));
    double max_abs_act = compute_sc12_max_abs_act(st.sc);
    double w_norm = compute_sc12_weight_norm(st.sc);
    double mod_mean = 0.25 * (std::fabs(o.nu_ne) + std::fabs(o.nu_da) + std::fabs(o.mu_val) + std::fabs(o.mu_int));
    double mod_max = std::max({std::fabs(o.nu_ne), std::fabs(o.nu_da), std::fabs(o.mu_val), std::fabs(o.mu_int)});

    std::ostringstream os;
    os << std::setprecision(7)
       << "{\"wall_utc\":\"" << format_utc_iso8601() << "\""
       << ",\"active_compute_sec\":" << active_sec
       << ",\"wall_elapsed_sec\":" << wall_sec
       << ",\"paused_sec\":0.0"
       << ",\"tick\":" << st.sc.tick
       << ",\"experiential_events\":" << st.world.stim_ticks
       << ",\"quiet_frac\":" << quiet_frac
       << ",\"mean_act\":" << mean_act
       << ",\"max_abs_act\":" << max_abs_act
       << ",\"finite_ok\":" << (o.finite_ok ? "true" : "false")
       << ",\"weight_norm\":" << w_norm
       << ",\"mod_summary\":{\"mean\":" << mod_mean << ",\"max\":" << mod_max << "}"
       << ",\"pending_cmds\":" << pending_cmds
       << ",\"last_ckpt_id\":";
    if (last_ckpt_id.empty()) os << "null";
    else os << "\"" << json_escape(last_ckpt_id) << "\"";
    os << ",\"exper_ticks\":" << st.world.exper_ticks
       << ",\"stim_ticks\":" << st.world.stim_ticks
       << ",\"quiet_ticks\":" << st.world.quiet_ticks
       << ",\"regime\":\"" << json_escape(st.world.current_regime_name()) << "\""
       << ",\"sc12_variant\":\"" << json_escape(st.world.sc12_variant) << "\""
       << ",\"rev_sign\":" << st.world.rev_sign
       << ",\"reversal_count\":" << st.world.reversal_count
       << ",\"s_mean_act\":" << o.s_mean_act
       << ",\"d_mean_act\":" << o.d_mean_act
       << ",\"cross_coherence\":" << o.cross_coherence
       << ",\"collision_energy\":" << o.collision_energy
       << ",\"pred_error\":" << o.pred_error
       << ",\"nu_ne\":" << o.nu_ne
       << ",\"nu_da\":" << o.nu_da
       << ",\"mu_val\":" << o.mu_val
       << ",\"mu_int\":" << o.mu_int
       << ",\"quiet_flag\":" << o.quiet_flag
       << ",\"fam_val_gap\":" << st.world.last_fam_val_gap
       << ",\"rev_val_gap\":" << st.world.last_rev_val_gap
       << ",\"dist_abs_val\":" << st.world.last_dist_abs_val
       << ",\"quiet_rest_frac\":" << st.world.last_quiet_rest_frac
       << ",\"silent_coll_mean\":" << st.world.last_silent_coll_mean
       << ",\"probe_count\":" << st.world.probe_count
       << "}\n";
    return os.str();
}

int run_trajectory(const VivariumOpts& opt) {
    if (opt.individual_dir.empty()) {
        throw std::runtime_error("--individual-dir is required for mode=" + opt.mode);
    }
    install_signal_handlers();
    std::filesystem::path ind_dir(opt.individual_dir);
    std::filesystem::create_directories(ind_dir);
    IndividualMetaInfo meta = load_individual_meta_info(ind_dir);
    uint64_t ckpt_seq = meta.next_ckpt_seq;
    std::string last_ckpt_id;

    FullStateSC12 st;
    if (!opt.resume_ckpt.empty()) {
        try {
            std::string bin_sha;
            auto payload = load_and_verify_checkpoint_fail_closed(opt.resume_ckpt, SC18_SUBSTRATE_SC12, bin_sha);
            st.deserialize_payload(payload);
            std::filesystem::path rp(opt.resume_ckpt);
            std::string fn = rp.filename().string();
            if (fn.size() > 4 && fn.compare(fn.size() - 4, 4, ".bin") == 0) {
                last_ckpt_id = fn.substr(0, fn.size() - 4);
            }
        } catch (const std::exception& e) {
            write_status_json(ind_dir, meta, "faulted", 0, false, "", std::string("resume_failed: ") + e.what());
            throw;
        }
    } else {
        st.init(opt.seed, opt.sc12_variant);
    }

    std::ofstream tel_ofs;
    if (!opt.no_telemetry) {
        tel_ofs.open(ind_dir / "telemetry.jsonl", std::ios::app);
        if (!tel_ofs) throw std::runtime_error("Cannot open telemetry.jsonl");
    }

    auto t_start = std::chrono::steady_clock::now();
    auto t_last_ckpt = t_start;
    auto t_last_hb = t_start;
    int64_t ticks_executed = 0;
    int64_t start_tick = st.sc.tick;
    bool stop_requested = false;
    bool stop_wants_ckpt = true;
    std::string stop_reason = "";
    bool all_finite = st.sc.check_finite();

    write_status_json(ind_dir, meta, "running", st.sc.tick, all_finite, last_ckpt_id, "");

    double s_act_sum = 0.0, d_act_sum = 0.0, quiet_sum = 0.0, s_act_max = 0.0, d_act_max = 0.0;
    StepOutcome last_out{};
    last_out.finite_ok = all_finite;

    auto do_apply_steer = [&](const JsonVal& payload, std::string& err) -> bool {
        if (payload.type != JsonVal::Object) {
            err = "payload must be an object";
            return false;
        }
        if (payload.get_bool("clear_override", false)) {
            st.world.regime_override.clear();
            st.world.quiet_prob = 0.0f;
            st.world.noise_sd = 0.02f;
        }
        if (payload.has("regime_override")) {
            std::string ro = payload.get_str("regime_override");
            if (!ro.empty() && ro != "quiet" && ro != "reversal" && ro != "familiar" && ro != "novel") {
                err = "unsupported regime_override: " + ro;
                return false;
            }
            st.world.regime_override = ro;
        }
        if (payload.has("noise_sd")) {
            double v = payload.get_num("noise_sd", -1.0);
            if (!std::isfinite(v) || v < 0.0 || v > 1.0) {
                err = "noise_sd must be in [0, 1]";
                return false;
            }
            st.world.noise_sd = static_cast<float>(v);
        }
        if (payload.has("quiet_prob")) {
            double v = payload.get_num("quiet_prob", -1.0);
            if (!std::isfinite(v) || v < 0.0 || v > 1.0) {
                err = "quiet_prob must be in [0, 1]";
                return false;
            }
            st.world.quiet_prob = static_cast<float>(v);
        }
        if (payload.get_bool("flip_reversal", false)) {
            st.world.rev_sign = -st.world.rev_sign;
            st.world.reversal_count++;
        }
        return true;
    };

    auto do_publish_ckpt = [&](bool milestone, const std::string& reason) -> CkptPublishResult {
        double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        auto payload = st.serialize_payload();
        auto res = publish_atomic_checkpoint(
            ind_dir, meta, ckpt_seq++, SC18_SUBSTRATE_SC12, "ReciprocalContinuum",
            st.seed, st.sc.tick, st.world.stim_ticks, elapsed, elapsed, st.compute_rng_sha256(),
            milestone, reason, payload
        );
        last_ckpt_id = res.ckpt_id;
        return res;
    };

    auto trigger_ckpt_cmd = [&](bool milestone, const std::string& reason) {
        return do_publish_ckpt(milestone, reason);
    };

    // Poll commands at entry
    poll_commands_dir(ind_dir, st.sc.tick, opt.no_ckpt, st.processed_cmd_ids,
                      stop_requested, stop_wants_ckpt, stop_reason, do_apply_steer, trigger_ckpt_cmd);

    while (!stop_requested) {
        if (g_sigterm_received) {
            stop_requested = true;
            stop_wants_ckpt = true;
            stop_reason = "sigterm";
            break;
        }
        if (opt.max_ticks > 0 && st.sc.tick >= opt.max_ticks) {
            stop_reason = "max_ticks";
            break;
        }
        if (opt.add_ticks > 0 && ticks_executed >= opt.add_ticks) {
            stop_reason = "add_ticks";
            break;
        }
        if (opt.max_wall_sec > 0.0) {
            double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
            if (el >= opt.max_wall_sec) {
                stop_reason = "max_wall_sec";
                break;
            }
        }

        last_out = st.world.step_world(st.sc);
        ticks_executed++;
        if (!last_out.finite_ok) {
            all_finite = false;
            write_status_json(ind_dir, meta, "faulted", st.sc.tick, false, last_ckpt_id, "non_finite_state");
            std::cerr << "ERROR: non-finite state detected at tick " << st.sc.tick << "\n";
            return 2;
        }

        s_act_sum += last_out.s_mean_act;
        d_act_sum += last_out.d_mean_act;
        quiet_sum += last_out.quiet_flag;
        s_act_max = std::max(s_act_max, static_cast<double>(last_out.s_mean_act));
        d_act_max = std::max(d_act_max, static_cast<double>(last_out.d_mean_act));

        if (!opt.no_telemetry && (st.sc.tick % opt.telemetry_interval == 0)) {
            double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
            int p_cmds = count_pending_commands(ind_dir);
            tel_ofs << format_telemetry_line(st, last_out, el, el, p_cmds, last_ckpt_id);
        }

        if ((ticks_executed % 64) == 0) {
            poll_commands_dir(ind_dir, st.sc.tick, opt.no_ckpt, st.processed_cmd_ids,
                              stop_requested, stop_wants_ckpt, stop_reason, do_apply_steer, trigger_ckpt_cmd);
            if (!opt.no_telemetry) tel_ofs.flush();
            auto now_tp = std::chrono::steady_clock::now();
            if (std::chrono::duration<double>(now_tp - t_last_hb).count() >= 1.0) {
                write_status_json(ind_dir, meta, "running", st.sc.tick, all_finite, last_ckpt_id, "");
                t_last_hb = now_tp;
            }
        }

        if (!opt.no_ckpt) {
            bool need_ckpt = false;
            if (opt.ckpt_interval_ticks > 0 && (st.sc.tick % opt.ckpt_interval_ticks == 0)) {
                need_ckpt = true;
            }
            if (!need_ckpt && opt.ckpt_interval_sec > 0.0 && (ticks_executed % 256 == 0)) {
                double since_c = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_last_ckpt).count();
                if (since_c >= opt.ckpt_interval_sec) need_ckpt = true;
            }
            if (need_ckpt) {
                do_publish_ckpt(false, "periodic");
                t_last_ckpt = std::chrono::steady_clock::now();
            }
        }
    }

    if (stop_reason.empty()) stop_reason = "completed";

    // Final command poll before exit
    poll_commands_dir(ind_dir, st.sc.tick, opt.no_ckpt, st.processed_cmd_ids,
                      stop_requested, stop_wants_ckpt, stop_reason, do_apply_steer, trigger_ckpt_cmd);
    if (!opt.no_telemetry) tel_ofs.flush();

    CkptPublishResult final_ckpt;
    if (!opt.no_ckpt && stop_wants_ckpt) {
        final_ckpt = do_publish_ckpt(false, stop_reason);
    }
    write_status_json(ind_dir, meta, "stopped", st.sc.tick, all_finite, last_ckpt_id, stop_reason);

    std::string final_state_sha = (!opt.no_ckpt && stop_wants_ckpt) ? final_ckpt.sha256 : st.compute_envelope_sha256();
    double wall_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    double tps = (wall_sec > 1e-9) ? (static_cast<double>(ticks_executed) / wall_sec) : 0.0;

    std::string sub_label = "SC12_RECIPROCAL_CONTINUUM";
    if (st.world.sc12_variant == "single_scale") sub_label = "SC12_V2_SINGLE_SCALE";
    else if (st.world.sc12_variant == "bounded_wmat") sub_label = "SC12_V2_BOUNDED_WMAT";

    std::ostringstream summary;
    summary << std::fixed << std::setprecision(6)
            << "{"
            << "\"substrate\":\"" << sub_label << "\","
            << "\"sc12_variant\":\"" << json_escape(st.world.sc12_variant) << "\","
            << "\"substrate_id\":" << SC18_SUBSTRATE_SC12 << ","
            << "\"seed\":" << st.seed << ","
            << "\"start_tick\":" << start_tick << ","
            << "\"end_tick\":" << st.sc.tick << ","
            << "\"ticks_executed\":" << ticks_executed << ","
            << "\"wall_sec\":" << wall_sec << ","
            << "\"ticks_per_sec\":" << tps << ","
            << "\"finite_ok\":" << (all_finite ? "true" : "false") << ","
            << "\"s_mean_act_avg\":" << (ticks_executed > 0 ? s_act_sum / ticks_executed : 0.0) << ","
            << "\"d_mean_act_avg\":" << (ticks_executed > 0 ? d_act_sum / ticks_executed : 0.0) << ","
            << "\"s_mean_act_max\":" << s_act_max << ","
            << "\"d_mean_act_max\":" << d_act_max << ","
            << "\"quiet_frac\":" << (ticks_executed > 0 ? quiet_sum / ticks_executed : 0.0) << ","
            << "\"last_fam_val_gap\":" << st.world.last_fam_val_gap << ","
            << "\"last_rev_val_gap\":" << st.world.last_rev_val_gap << ","
            << "\"last_dist_abs_val\":" << st.world.last_dist_abs_val << ","
            << "\"last_quiet_rest_frac\":" << st.world.last_quiet_rest_frac << ","
            << "\"last_silent_coll_mean\":" << st.world.last_silent_coll_mean << ","
            << "\"final_state_sha256\":\"" << final_state_sha << "\","
            << "\"ckpt_path\":\"" << json_escape(final_ckpt.bin_path) << "\""
            << "}\n";

    if (opt.mode == "qualify") {
        atomic_write_string(ind_dir / "qualify_report.json", summary.str());
    }
    std::cout << summary.str();
    return all_finite ? 0 : 2;
}

} // namespace

int main(int argc, char** argv) {
    try {
        VivariumOpts opt = parse_vivarium_args(argc, argv);
        if (opt.sc12_variant != "default" && opt.sc12_variant != "single_scale" && opt.sc12_variant != "bounded_wmat") {
            throw std::runtime_error("Invalid --sc12-variant: " + opt.sc12_variant + " (expected default|single_scale|bounded_wmat)");
        }
        if (opt.mode == "run") {
            return run_trajectory(opt);
        } else if (opt.mode == "qualify") {
            VivariumOpts qopt = opt;
            if (qopt.max_ticks <= 0 && qopt.add_ticks <= 0 && qopt.max_wall_sec <= 0.0) {
                qopt.max_ticks = 60000;
            }
            if (qopt.individual_dir.empty()) {
                qopt.individual_dir = (std::filesystem::temp_directory_path() / ("so18_sc12_qualify_" + std::to_string(::getpid()))).string();
            }
            return run_trajectory(qopt);
        } else if (opt.mode == "verify-parity") {
            return run_verify_parity_common(argv[0], opt, "SC12_RECIPROCAL_CONTINUUM", false);
        } else if (opt.mode == "test-recovery") {
            return run_test_recovery_common(argv[0], opt, "SC12_RECIPROCAL_CONTINUUM", SC18_SUBSTRATE_RCOMM);
        }
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
