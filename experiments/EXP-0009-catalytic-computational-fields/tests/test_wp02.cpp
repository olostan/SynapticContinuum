#include "test_wp02.hpp"
#include "../src/wp02_field.hpp"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <vector>

namespace c3f {

namespace {

struct Wp02TestRec {
    std::string id;
    bool passed = false;
    std::string detail;
};

static std::string esc(const std::string& s) {
    std::string out;
    for (char c : s) {
        if (c == '"') out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else if (c == '\n') out += "\\n";
        else out.push_back(c);
    }
    return out;
}

// Construct an engineered positive-control relay field (32x32, receptor at x=0, motor at x=4):
// If cue_selective == false (A1 reflex): copies physical contact ch0 -> motor ch4 at x=0 and diffuses ch4 eastward.
// If cue_selective == true  (A2 cue-selective): copies precursor_cue ch1 (signed by harmful_polarity) -> ch4 and diffuses eastward.
static void install_engineered_relay(Wp02State& st, bool cue_selective) {
    std::fill(st.f3.act.begin(), st.f3.act.end(), 0.0f);
    std::fill(st.f3.ops.begin(), st.f3.ops.end(), 0u);
    std::fill(st.f3.theta.begin(), st.f3.theta.end(), 0.0f);
    std::fill(st.h.begin(), st.h.end(), 0.0f);
    std::fill(st.m.begin(), st.m.end(), 0.0f);

    uint32_t src_ch = cue_selective ? 1u : 0u;
    // Match polarity: if cue_selective and harmful_polarity < 0, invert via negative alpha_s on MIX?
    // Even simpler: for cue_selective, force world polarity = +1 in the fixture or use sign-matched gain!
    // Here we use positive MIX (gain_q=255 -> alpha_s ~ +1) which copies +src_ch into ch4.
    uint32_t y0 = st.f3.grid_h / 4;
    uint32_t y1 = y0 + std::max(1u, st.f3.grid_h / 2);
    for (uint32_t y = y0; y < y1; ++y) {
        for (uint32_t x = 0; x <= st.motor_col_x; ++x) {
            uint32_t cid = y * st.f3.grid_w + x;
            uint32_t* P = st.f3.ops.data() + static_cast<size_t>(cid) * 16;
            if (x == 0) {
                P[0] = f3_pack_op(OP_MIX, src_ch, 4, 0, 255, 0, 0);
                P[1] = f3_pack_op(OP_MIX, src_ch, 4, 0, 255, 0, 0);
                P[2] = f3_pack_op(OP_MIX, src_ch, 4, 0, 255, 0, 0);
                // Zero-bias multiplicative relay gain (alpha_s=-1 with empty ch5=0 -> a[4] *= 1.5 per slot, stays 0 when input=0!)
                P[3] = f3_pack_op(OP_MIX, 5, 4, 0, 0, 0, 0);
                P[4] = f3_pack_op(OP_MIX, 5, 4, 0, 0, 0, 0);
                P[5] = f3_pack_op(OP_MIX, 5, 4, 0, 0, 0, 0);
                P[6] = f3_pack_op(OP_DIFFUSE_NBR, 4, 0, 0, 255, 0, 0);
                P[7] = f3_pack_op(OP_DIFFUSE_NBR, 4, 0, 0, 255, 0, 0);
            } else {
                P[0] = f3_pack_op(OP_DIFFUSE_NBR, 4, 0, 0, 255, 0, 0);
                P[1] = f3_pack_op(OP_DIFFUSE_NBR, 4, 0, 0, 255, 0, 0);
            }
        }
    }
}

static Wp02TestRec run_w0(MetalEngine& metal) {
    Wp02TestRec rec{"W0_A0_ACTIVITY_MOD_PARITY", true, ""};
    std::ostringstream oss;

    // 1. Dormant memory preservation (when a=0, h=0, ops=0, theta MUST stay bit-exact under R2!)
    {
        Wp02State st{};
        wp02_init(st, 16, 16, 101, 2026, LAW_R2_PLAST, TW_DISCONNECTED_SENSOR, 0);
        std::fill(st.f3.act.begin(), st.f3.act.end(), 0.0f);
        std::fill(st.f3.ops.begin(), st.f3.ops.end(), 0u);
        std::vector<float> th_init = st.f3.theta;
        metal.run_wp02_world_ticks(st, 5);
        if (st.f3.theta != th_init || wp02_conservation_residual(st) != 0) {
            rec.passed = false;
            oss << "[FAIL dormant theta erased or dR!=0] ";
        }
    }

    // 1b. Random-field no-input + pulse/silence check (bounded & finite; does not assume zero activity under nonzero MIX theta)
    {
        Wp02State st{};
        wp02_init(st, 16, 16, 109, 2026, LAW_R2_PLAST, TW_DISCONNECTED_SENSOR, 0);
        metal.run_wp02_world_ticks(st, 4);
        float pulse[4] = {1.0f, 1.0f, 0.0f, 0.0f};
        wp02_inject_receptor_patch(st, pulse);
        metal.run_wp02_world_ticks(st, 4);
        bool all_fin = true;
        for (float v : st.f3.act) if (!std::isfinite(v) || std::abs(v) > kActBound + 1e-4f) all_fin = false;
        if (!all_fin || wp02_conservation_residual(st) != 0 || st.f3.telem.safety_flags != 0) {
            rec.passed = false;
            oss << "[FAIL random-field no-input/pulse stability] ";
        }
    }

    // 2. World-tick-scale delayed cue eligibility preservation (h[5] preserves >50% after 3 world ticks = 48 epochs!)
    {
        Wp02State st{};
        wp02_init(st, 16, 16, 101, 2026, LAW_R1_FROZEN, TW_DISCONNECTED_SENSOR, kWp02ClampM);
        std::fill(st.f3.act.begin(), st.f3.act.end(), 0.0f);
        std::fill(st.f3.ops.begin(), st.f3.ops.end(), 0u);
        std::fill(st.h.begin(), st.h.end(), 0.0f);
        // Set slow sensory cue trace h[5] = 1.0 on cell 0, run 3 world ticks (48 epochs) with zero input
        st.h[5] = 1.0f;
        metal.run_wp02_world_ticks(st, 3);
        // 0.99^48 = 0.61729
        if (st.h[5] < 0.55f || st.h[5] > 0.70f) {
            rec.passed = false;
            oss << "[FAIL delayed cue eligibility h[5]=" << st.h[5] << " expected ~0.617] ";
        }
    }

    // 2b. Channel-aligned R2 update direction check (opposite-sign errors on ch0/ch1 do NOT cancel!)
    {
        Wp02State st{};
        wp02_init(st, 16, 16, 101, 2026, LAW_R2_PLAST, TW_DISCONNECTED_SENSOR, kWp02ClampM);
        std::fill(st.f3.act.begin(), st.f3.act.end(), 0.0f);
        std::fill(st.f3.ops.begin(), st.f3.ops.end(), 0u);
        std::fill(st.f3.theta.begin(), st.f3.theta.end(), 0.0f);
        std::fill(st.h.begin(), st.h.end(), 0.0f);
        uint32_t rec_cid = (st.f3.grid_h / 4) * st.f3.grid_w + 0u; // receptor cell at x=0
        st.h[static_cast<size_t>(rec_cid) * 16 + 4] = 1.0f; // slow trace ch0
        st.h[static_cast<size_t>(rec_cid) * 16 + 5] = 1.0f; // slow trace ch1
        // Inject opposite-sign receptor external errors on ch0 (+1) and ch1 (-1) via manual single-epoch test:
        // Use interior cell with pred_prev=0 and a[0]=+1, a[1]=-1 so sum is 0 but channel-aligned drives are +1 and -1!
        uint32_t int_cid = (st.f3.grid_h / 2) * st.f3.grid_w + 4u;
        st.f3.act[static_cast<size_t>(int_cid) * 16 + 0] = 1.0f;
        st.f3.act[static_cast<size_t>(int_cid) * 16 + 1] = -1.0f;
        st.h[static_cast<size_t>(int_cid) * 16 + 4] = 1.0f;
        st.h[static_cast<size_t>(int_cid) * 16 + 5] = 1.0f;
        wp02_step_world_tick_cpu(st, 1);
        float th4 = st.f3.theta[static_cast<size_t>(int_cid) * 16 + 4];
        float th5 = st.f3.theta[static_cast<size_t>(int_cid) * 16 + 5];
        if (!(th4 > 1e-3f && th5 < -1e-3f)) {
            rec.passed = false;
            oss << "[FAIL channel-aligned R2 direction th4=" << th4 << " th5=" << th5 << "] ";
        }
    }

    // 3. Causal modulation & plasticity ablations (clampM, severAtoM, severMtoA, freezePlast)
    {
        Wp02State intact{}, clamped{}, sev_am{}, sev_ma{}, frz_p{};
        wp02_init(intact, 32, 32, 101, 2026, LAW_R2_PLAST, TW_NORMAL, 0);
        wp02_init(clamped, 32, 32, 101, 2026, LAW_R2_PLAST, TW_NORMAL, kWp02ClampM);
        wp02_init(sev_am, 32, 32, 101, 2026, LAW_R2_PLAST, TW_NORMAL, kWp02SeverAtoM);
        wp02_init(sev_ma, 32, 32, 101, 2026, LAW_R2_PLAST, TW_NORMAL, kWp02SeverMtoA);
        wp02_init(frz_p, 32, 32, 101, 2026, LAW_R2_PLAST, TW_NORMAL, kWp02FreezePlast);
        std::vector<float> frz_th0 = frz_p.f3.theta;
        metal.run_wp02_world_ticks(intact, 4);
        metal.run_wp02_world_ticks(clamped, 4);
        metal.run_wp02_world_ticks(sev_am, 4);
        metal.run_wp02_world_ticks(sev_ma, 4);
        metal.run_wp02_world_ticks(frz_p, 4);

        double m_int = 0.0, m_clp = 0.0, m_sev = 0.0;
        for (float v : intact.m) m_int += std::abs(v);
        for (float v : clamped.m) m_clp += std::abs(v);
        for (float v : sev_am.m) m_sev += std::abs(v);
        if (m_int < 1.0 || m_clp != 0.0 || m_sev != 0.0 ||
            sev_ma.f3.act == intact.f3.act ||
            frz_p.f3.theta != frz_th0 || frz_p.wp02_telem.param_updates != 0) {
            rec.passed = false;
            oss << "[FAIL mod/plast ablations int=" << m_int << " clp=" << m_clp << " sev=" << m_sev << "] ";
        }
    }

    // 4. Full CPU vs Metal parity across R1, R2, R3, R3_YOKED (r_micro, ops, act, theta, h, m, pred_prev, param_updates, struct_edits, dR==0)
    double max_diff_all = 0.0;
    for (Wp02Law lw : {LAW_R1_FROZEN, LAW_R2_PLAST, LAW_R3_STRUCT, LAW_R3_YOKED}) {
        Wp02State cpu_st{}, gpu_st{};
        // Use fast mut rate here so R3/R3_YOKED actually trigger structural edits in 1 tick!
        wp02_init(cpu_st, 32, 32, 101, 2026, lw, TW_NORMAL, 0, kDefaultR3FastMutU32);
        gpu_st = cpu_st;
        wp02_step_world_tick_cpu(cpu_st, 4);
        metal.run_wp02_world_ticks(gpu_st, 1);

        int64_t dr_c = wp02_conservation_residual(cpu_st);
        int64_t dr_g = wp02_conservation_residual(gpu_st);
        bool r_eq = true;
        for (uint32_t i = 0; i < cpu_st.f3.n_cells; ++i) {
            if (cpu_st.f3.meta[i].r_micro != gpu_st.f3.meta[i].r_micro) r_eq = false;
        }
        bool ops_eq = (cpu_st.f3.ops == gpu_st.f3.ops);
        auto max_vec_diff = [](const std::vector<float>& a, const std::vector<float>& b) {
            double md = 0.0;
            for (size_t i = 0; i < a.size(); ++i) md = std::max(md, std::abs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
            return md;
        };
        double md = std::max({
            max_vec_diff(cpu_st.f3.act, gpu_st.f3.act),
            max_vec_diff(cpu_st.f3.theta, gpu_st.f3.theta),
            max_vec_diff(cpu_st.h, gpu_st.h),
            max_vec_diff(cpu_st.m, gpu_st.m),
            max_vec_diff(cpu_st.pred_prev, gpu_st.pred_prev)
        });
        if (md > max_diff_all) max_diff_all = md;
        bool cnt_eq = (cpu_st.wp02_telem.param_updates == gpu_st.wp02_telem.param_updates &&
                       cpu_st.wp02_telem.struct_proposals == gpu_st.wp02_telem.struct_proposals &&
                       cpu_st.wp02_telem.struct_effective_edits == gpu_st.wp02_telem.struct_effective_edits);
        if (dr_c != 0 || dr_g != 0 || !r_eq || !ops_eq || !cnt_eq || md > 1e-4) {
            rec.passed = false;
            oss << "[FAIL CPU/Metal law=" << lw << " dr_c=" << dr_c << " dr_g=" << dr_g
                << " r_eq=" << r_eq << " ops_eq=" << ops_eq << " cnt_eq=" << cnt_eq << " md=" << md << "] ";
        }
    }

    // 5. Explicit NaN injection recovery guard on CPU and Metal + unclipped raw MSE vs clipped plasticity signal
    {
        Wp02State sc{};
        wp02_init(sc, 16, 16, 101, 2026, LAW_R2_PLAST, TW_NORMAL, 0);
        float pred_v[4] = {-4.0f, 0.0f, 0.0f, 0.0f};
        float rec_v[4]  = {+2.0f, 0.0f, 0.0f, 0.0f};
        float prev_v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        wp02_score_external_prediction(sc, pred_v, rec_v, prev_v);
        // Raw squared error = (2 - (-4))^2 = 36.0; plasticity signal clipped to +4.0!
        if (std::abs(sc.wp02_telem.ext_pred_sq_err[0] - 36.0) > 1e-6 ||
            std::abs(sc.ext_err_receptor[0] - 4.0f) > 1e-6f ||
            sc.f3.telem.safety_flags != 0) {
            rec.passed = false;
            oss << "[FAIL unclipped MSE vs clipped signal sq=" << sc.wp02_telem.ext_pred_sq_err[0]
                << " sig=" << sc.ext_err_receptor[0] << "] ";
        }
        float nan_pred[4] = {std::numeric_limits<float>::quiet_NaN(), 0.0f, 0.0f, 0.0f};
        wp02_score_external_prediction(sc, nan_pred, rec_v, prev_v);
        if ((sc.f3.telem.safety_flags & kSafetyNonFinite) == 0) {
            rec.passed = false;
            oss << "[FAIL nonfinite forecast not flagged] ";
        }

        Wp02State cpu_nan{}, gpu_nan{};
        wp02_init(cpu_nan, 16, 16, 101, 2026, LAW_R2_PLAST, TW_NORMAL, 0);
        cpu_nan.f3.act[0] = std::numeric_limits<float>::quiet_NaN();
        cpu_nan.f3.theta[3] = std::numeric_limits<float>::infinity();
        gpu_nan = cpu_nan;
        wp02_step_world_tick_cpu(cpu_nan, 1);
        metal.run_wp02_world_ticks(gpu_nan, 1);
        bool cpu_ok = ((cpu_nan.f3.telem.safety_flags & kSafetyNonFinite) != 0) && std::isfinite(cpu_nan.f3.act[0]) && std::isfinite(cpu_nan.f3.theta[3]);
        bool gpu_ok = ((gpu_nan.f3.telem.safety_flags & kSafetyNonFinite) != 0) && std::isfinite(gpu_nan.f3.act[0]) && std::isfinite(gpu_nan.f3.theta[3]);
        if (!cpu_ok || !gpu_ok) {
            rec.passed = false;
            oss << "[FAIL NaN guard cpu_ok=" << cpu_ok << " gpu_ok=" << gpu_ok << "] ";
        }
    }

    if (rec.passed) {
        oss << std::scientific << std::setprecision(3)
            << "Dormant theta preserved; 48-ep eligibility=0.617; channel-aligned R2 verified; "
            << "R1/R2/R3/R3_YOKED full CPU=Metal parity (act/theta/h/m/pred/ops/r/counts), max_diff=" << max_diff_all
            << "; NaN guard verified";
    }
    rec.detail = oss.str();
    return rec;
}

static Wp02TestRec run_w1(MetalEngine& metal) {
    Wp02TestRec rec{"W1_A1_REFLEX_AND_A2_CUE_RELAY", true, ""};
    std::ostringstream oss;

    // A1: Physical touch-withdrawal reflex (contact ch0 -> motor ch4, NO cue channel!)
    // Enabled by TW_PHASE_CONTACT_SENSE -> TW_PHASE_CONTACT_SCORE window!
    auto run_contact_reflex = [&](TouchWorldMode mode) -> TouchWorldState {
        Wp02State st{};
        wp02_init(st, 32, 32, 101, 3001, LAW_R1_FROZEN, mode, kWp02ClampM);
        touch_world_init(st.world, 3001, false, +1);
        install_engineered_relay(st, false); // contact ch0 -> motor ch4 ONLY
        metal.run_wp02_world_ticks(st, 300);
        if (wp02_conservation_residual(st) != 0) rec.passed = false;
        return st.world;
    };

    // A2: Cue-selective relay (precursor cue ch1 -> motor ch4, polarity +1)
    auto run_cue_relay = [&](TouchWorldMode mode) -> TouchWorldState {
        Wp02State st{};
        wp02_init(st, 32, 32, 101, 3001, LAW_R1_FROZEN, mode, kWp02ClampM);
        touch_world_init(st.world, 3001, false, +1);
        install_engineered_relay(st, true); // precursor cue ch1 -> motor ch4
        metal.run_wp02_world_ticks(st, 300);
        if (wp02_conservation_residual(st) != 0) rec.passed = false;
        return st.world;
    };

    TouchWorldState a1_pos = run_contact_reflex(TW_NORMAL);
    TouchWorldState a1_nosens = run_contact_reflex(TW_DISCONNECTED_SENSOR);
    TouchWorldState a1_noact = run_contact_reflex(TW_DISCONNECTED_ACTUATOR);

    TouchWorldState a2_pos = run_cue_relay(TW_NORMAL);
    TouchWorldState a2_nosens = run_cue_relay(TW_DISCONNECTED_SENSOR);
    TouchWorldState a2_noact = run_cue_relay(TW_DISCONNECTED_ACTUATOR);

    double a1_hit = a1_pos.trials_harmful > 0 ? static_cast<double>(a1_pos.withdraw_on_harmful) / a1_pos.trials_harmful : 0.0;
    double a1_fa = a1_pos.trials_harmless > 0 ? static_cast<double>(a1_pos.withdraw_on_harmless) / a1_pos.trials_harmless : 0.0;
    double a2_hit = a2_pos.trials_harmful > 0 ? static_cast<double>(a2_pos.withdraw_on_harmful) / a2_pos.trials_harmful : 0.0;
    double a2_fa = a2_pos.trials_harmless > 0 ? static_cast<double>(a2_pos.withdraw_on_harmless) / a2_pos.trials_harmless : 0.0;

    if (a1_hit < 0.80 || a1_fa < 0.80 || a1_nosens.withdraw_on_harmful != 0 || a1_noact.withdraw_on_harmful != 0 ||
        a2_hit < 0.80 || a2_fa > 0.10 || a2_nosens.withdraw_on_harmful != 0 || a2_noact.withdraw_on_harmful != 0) {
        rec.passed = false;
        oss << "[FAIL W1 A1(hit=" << a1_hit << ",fa=" << a1_fa << ") A2(hit=" << a2_hit << ",fa=" << a2_fa << ")] ";
    } else {
        oss << std::fixed << std::setprecision(3)
            << "A1 physical contact reflex hit=" << a1_hit << "/fa=" << a1_fa
            << "; A2 cue-selective relay hit=" << a2_hit << "/fa=" << a2_fa
            << " (net=" << touch_world_net_score(a2_pos) << "); disconnected sensor/actuator = 0.0";
    }
    rec.detail = oss.str();
    return rec;
}

static Wp02TestRec run_w2(MetalEngine& metal) {
    Wp02TestRec rec{"W2_A2_BASELINES_EXT_PRED_FROZEN_PROBE", true, ""};
    std::ostringstream oss;

    // Test both +1 (odd seed 4001) and -1 (even seed 4000) arbitrary cue polarities!
    auto base_pos = eval_touch_world_baselines(4001, 800);
    auto base_neg = eval_touch_world_baselines(4000, 800);
    if (!(base_pos.harmful_polarity == +1 && base_neg.harmful_polarity == -1 &&
          base_pos.cue_oracle_privileged_score > base_pos.local_linear_learner_score &&
          base_pos.local_linear_learner_score > base_pos.always_withdraw_score &&
          base_pos.local_linear_learner_score > base_pos.never_withdraw_score &&
          base_neg.cue_oracle_privileged_score > base_neg.local_linear_learner_score &&
          base_neg.local_linear_learner_score > base_neg.direct_cue_threshold_score)) {
        rec.passed = false;
        oss << "[FAIL polarity baselines pos_lin=" << base_pos.local_linear_learner_score
            << " neg_lin=" << base_neg.local_linear_learner_score
            << " neg_direct=" << base_neg.direct_cue_threshold_score << "] ";
    }

    // Bounded exploratory R2, R3, R3_YOKED + external prediction accounting + cloned frozen eval probe
    Wp02State s_r2{}, s_r3{}, s_yoked{};
    wp02_init(s_r2, 32, 32, 101, 4001, LAW_R2_PLAST, TW_NORMAL, 0);
    wp02_init(s_r3, 32, 32, 101, 4001, LAW_R3_STRUCT, TW_NORMAL, 0, kDefaultR3SlowMutU32);
    wp02_init(s_yoked, 32, 32, 101, 4001, LAW_R3_YOKED, TW_NORMAL, 0, kDefaultR3SlowMutU32);
    metal.run_wp02_world_ticks(s_r2, 80);
    metal.run_wp02_world_ticks(s_r3, 80);
    metal.run_wp02_world_ticks(s_yoked, 80);

    // Cloned frozen-plasticity probe (on Metal!) must NOT mutate live state and must preserve dR=0!
    Wp02State s_r2_before = s_r2;
    auto fe = wp02_run_frozen_eval_probe(s_r2, 9999, 60, &metal, true, 4);
    bool no_live_mut = (s_r2.f3.epoch == s_r2_before.f3.epoch && s_r2.f3.theta == s_r2_before.f3.theta &&
                        s_r2.world.tick == s_r2_before.world.tick);

    // Also verify R0 masked frozen probe
    Wp02State s_r0{};
    wp02_init(s_r0, 16, 16, 101, 4001, LAW_R0_ORIG_F3, TW_NORMAL, 0);
    auto fe_r0 = wp02_run_frozen_eval_probe(s_r0, 9999, 20, &metal, true, 4);

    double zero_mse = 0.0;
    for (int c = 0; c < 4; ++c) zero_mse += s_r2.wp02_telem.zero_pred_sq_err[c];
    if (wp02_conservation_residual(s_r2) != 0 || wp02_conservation_residual(s_r3) != 0 ||
        wp02_conservation_residual(s_yoked) != 0 || s_r2.wp02_telem.param_updates == 0 ||
        s_r2.wp02_telem.ext_pred_ticks != 80 || zero_mse <= 0.0 ||
        !no_live_mut || !fe.probe_valid || fe.probe_conservation_dr != 0 ||
        !fe_r0.probe_valid || !fe_r0.probe_r0_masked_frozen || fe.n_ticks != 60 || fe.zero_pred_mse <= 0.0) {
        rec.passed = false;
        oss << "[FAIL W2 ext_pred or frozen_probe no_mut=" << no_live_mut << " valid=" << fe.probe_valid
            << " r0_mask=" << fe_r0.probe_r0_masked_frozen << "] ";
    }

    if (rec.passed) {
        oss << std::fixed << std::setprecision(3)
            << "Polarity +/-1 baselines verified (neg_lin=" << base_neg.local_linear_learner_score
            << " > neg_direct=" << base_neg.direct_cue_threshold_score
            << "); frozen_probe zero-mutation OK (ext_mse=" << fe.ext_pred_mse
            << ", zero_mse=" << fe.zero_pred_mse << ", persist_mse=" << fe.persist_pred_mse
            << "); R3_slow eff_edits=" << s_r3.wp02_telem.struct_effective_edits
            << ", R3_yoked eff_edits=" << s_yoked.wp02_telem.struct_effective_edits << " (all dR=0)";
    }
    rec.detail = oss.str();
    return rec;
}

static Wp02TestRec run_w3(MetalEngine& metal) {
    Wp02TestRec rec{"W3_DYNAMIC_STABILITY_PROBES", true, ""};
    std::ostringstream oss;

    // Deterministic positive functional stability fixture:
    // Cue-selective relay recovers high hit_rate & low fa_rate after reset_act, while lesion_corridor degrades it
    // and a zero-output baseline fails (hit_rate == 0).
    Wp02State base{};
    wp02_init(base, 32, 32, 101, 5000, LAW_R2_PLAST, TW_NORMAL, kWp02ClampM);
    touch_world_init(base.world, 5000, false, +1);
    install_engineered_relay(base, true);
    metal.run_wp02_world_ticks(base, 40);

    Wp02State sham = base;
    Wp02State reset_st = base;
    Wp02State lesion_st = base;
    Wp02State zero_st{};
    wp02_init(zero_st, 32, 32, 101, 5000, LAW_R1_FROZEN, TW_NORMAL, kWp02ClampM);
    touch_world_init(zero_st.world, 5000, false, +1);
    std::fill(zero_st.f3.ops.begin(), zero_st.f3.ops.end(), 0u);
    std::fill(zero_st.f3.act.begin(), zero_st.f3.act.end(), 0.0f);

    wp02_apply_perturbation(reset_st, "reset_act", 777);
    wp02_apply_perturbation(lesion_st, "lesion_corridor", 777);

    double r_act_sum = 0.0;
    for (float v : reset_st.f3.act) r_act_sum += std::abs(v);
    uint64_t les_diff = 0;
    for (size_t i = 0; i < base.f3.ops.size(); ++i) if (base.f3.ops[i] != lesion_st.f3.ops[i]) les_diff++;

    // Run frozen-plasticity held-out eval probe after perturbations (positive recovery check!)
    auto fe_sham = wp02_run_frozen_eval_probe(sham, 5500, 240, nullptr, false, 4);
    auto fe_reset = wp02_run_frozen_eval_probe(reset_st, 5500, 240, nullptr, false, 4);
    auto fe_lesion = wp02_run_frozen_eval_probe(lesion_st, 5500, 240, nullptr, false, 4);
    auto fe_zero = wp02_run_frozen_eval_probe(zero_st, 5500, 240, nullptr, false, 4);

    // Also verify separate sever_a_to_m and sever_m_to_a perturbation flags
    Wp02State s_am = base, s_ma = base;
    wp02_apply_perturbation(s_am, "sever_a_to_m", 777);
    wp02_apply_perturbation(s_ma, "sever_m_to_a", 777);
    bool mod_flags_ok = ((s_am.ablation_flags & kWp02SeverAtoM) != 0 && (s_am.ablation_flags & kWp02SeverMtoA) == 0 &&
                         (s_ma.ablation_flags & kWp02SeverMtoA) != 0 && (s_ma.ablation_flags & kWp02SeverAtoM) == 0);

    if (r_act_sum != 0.0 || les_diff == 0 || !mod_flags_ok ||
        fe_reset.hit_rate < 0.80 || fe_reset.fa_rate > 0.10 ||
        fe_zero.hit_rate != 0.0 ||
        !(fe_lesion.motor_harmful_mean < 0.85 * fe_sham.motor_harmful_mean) ||
        wp02_conservation_residual(sham) != 0 ||
        wp02_conservation_residual(reset_st) != 0 ||
        wp02_conservation_residual(lesion_st) != 0) {
        rec.passed = false;
        oss << "[FAIL W3 stability sham_hit=" << fe_sham.hit_rate << " reset_hit=" << fe_reset.hit_rate
            << " reset_fa=" << fe_reset.fa_rate << " lesion_hit=" << fe_lesion.hit_rate
            << " sham_mot=" << fe_sham.motor_harmful_mean << " les_mot=" << fe_lesion.motor_harmful_mean
            << " zero_hit=" << fe_zero.hit_rate << " mod_flags=" << mod_flags_ok << "] ";
    } else {
        oss << std::fixed << std::setprecision(3)
            << "Positive stability fixture verified: sham_hit=" << fe_sham.hit_rate
            << " (mot=" << fe_sham.motor_harmful_mean << "), reset_recovery hit=" << fe_reset.hit_rate
            << "/fa=" << fe_reset.fa_rate << ", corridor_lesion mot=" << fe_lesion.motor_harmful_mean
            << " (" << les_diff << " ops), zero_hit=" << fe_zero.hit_rate
            << "; separate sever_a_to_m & sever_m_to_a verified";
    }
    rec.detail = oss.str();
    return rec;
}

static Wp02TestRec run_w4(MetalEngine& metal, const std::string& self_exe_path, const std::string& config_path) {
    Wp02TestRec rec{"W4_WORLD_FIELD_CHECKPOINT_PARITY", true, ""};
    std::ostringstream oss;

    std::string tmp_dir = "/tmp/c3f_wp02_w4_test";
    std::filesystem::remove_all(tmp_dir);
    std::filesystem::create_directories(tmp_dir);

    Wp02State full{};
    wp02_init(full, 32, 32, 101, 6001, LAW_R3_STRUCT, TW_NORMAL, 0, kDefaultR3SlowMutU32);
    Wp02State split = full;
    Wp02State sham_st = full;

    metal.run_wp02_world_ticks(full, 10);
    metal.run_wp02_world_ticks(split, 5);

    // Sham perturbation must be bit-exact no-op!
    metal.run_wp02_world_ticks(sham_st, 5);
    wp02_apply_perturbation(sham_st, "sham", 12345);
    metal.run_wp02_world_ticks(sham_st, 5);
    if (sham_st.f3.act != full.f3.act || sham_st.f3.ops != full.f3.ops || sham_st.f3.theta != full.f3.theta) {
        rec.passed = false;
        oss << "[FAIL sham continuation diverged] ";
    }

    CkptProvenance prov{};
    prov.law_config_sha256 = "1111111111111111111111111111111111111111111111111111111111111111";
    prov.binary_msl_sha256 = "2222222222222222222222222222222222222222222222222222222222222222";
    prov.backend_tag = "metal";
    if (!save_wp02_checkpoint(split, tmp_dir, prov)) {
        rec.passed = false;
        oss << "[FAIL save_wp02_checkpoint] ";
    } else {
        // Negative rejection tests BEFORE child overwrite
        Wp02State dummy{};
        std::string err;
        {
            Wp02CkptExpected bad_law{}; bad_law.check_law = true; bad_law.law = LAW_R1_FROZEN;
            if (load_wp02_checkpoint(dummy, tmp_dir, bad_law, &err)) { rec.passed = false; oss << "[FAIL accepted wrong law] "; }
        }
        {
            Wp02CkptExpected bad_shape{}; bad_shape.base.check_shape = true; bad_shape.base.n_cells = 256; bad_shape.base.grid_w = 16; bad_shape.base.grid_h = 16;
            if (load_wp02_checkpoint(dummy, tmp_dir, bad_shape, &err)) { rec.passed = false; oss << "[FAIL accepted wrong shape] "; }
        }
        {
            Wp02CkptExpected bad_seed{}; bad_seed.base.check_seed = true; bad_seed.base.seed = 999;
            if (load_wp02_checkpoint(dummy, tmp_dir, bad_seed, &err)) { rec.passed = false; oss << "[FAIL accepted wrong seed] "; }
        }
        {
            Wp02CkptExpected bad_wm{}; bad_wm.check_world_mode = true; bad_wm.world_mode = TW_YOKED_OUTCOME;
            if (load_wp02_checkpoint(dummy, tmp_dir, bad_wm, &err)) { rec.passed = false; oss << "[FAIL accepted wrong world_mode] "; }
        }

        // Fresh OS-process restart parity
        std::string cmd = "\"" + self_exe_path + "\" --mode wp02_child_verify --config \"" + config_path +
                          "\" --ckpt-dir \"" + tmp_dir + "\" --steps 5";
        int rc = std::system(cmd.c_str());
        Wp02State reloaded{};
        if (rc != 0 || !load_wp02_checkpoint(reloaded, tmp_dir) ||
            reloaded.f3.epoch != full.f3.epoch ||
            reloaded.world.tick != full.world.tick ||
            reloaded.f3.act != full.f3.act ||
            reloaded.f3.ops != full.f3.ops ||
            reloaded.f3.theta != full.f3.theta ||
            reloaded.ops_init != full.ops_init ||
            reloaded.theta_init != full.theta_init ||
            reloaded.h != full.h ||
            reloaded.m != full.m ||
            reloaded.pred_prev != full.pred_prev ||
            std::memcmp(&reloaded.world, &full.world, sizeof(TouchWorldState)) != 0 ||
            wp02_conservation_residual(reloaded) != 0) {
            rec.passed = false;
            oss << "[FAIL W4 fresh OS-process restart bit-exact parity rc=" << rc << "] ";
        }

        // Corrupt checkpoint byte rejection test
        for (auto& entry : std::filesystem::directory_iterator(tmp_dir)) {
            if (entry.path().extension() == ".bin") {
                std::fstream fs(entry.path(), std::ios::in | std::ios::out | std::ios::binary);
                fs.seekg(64);
                char b = 0; fs.read(&b, 1);
                b ^= 0x5A;
                fs.seekp(64); fs.write(&b, 1);
                fs.flush();
            }
        }
        if (load_wp02_checkpoint(dummy, tmp_dir, {}, &err)) {
            rec.passed = false;
            oss << "[FAIL accepted corrupted checkpoint] ";
        }
    }

    std::filesystem::remove_all(tmp_dir);
    if (rec.passed) {
        oss << "v3 WP-02 SHA-256 checkpoint + fresh OS-process restart + sham 100% bit-exact, dR=0; "
            << "rejected wrong law/shape/seed/world_mode and corrupted payload";
    }
    rec.detail = oss.str();
    return rec;
}

} // namespace

int run_wp02_child_verify(MetalEngine& metal, const std::string& ckpt_dir, uint64_t ticks) {
    Wp02State st{};
    if (!load_wp02_checkpoint(st, ckpt_dir)) return 2;
    metal.run_wp02_world_ticks(st, ticks);
    if (!save_wp02_checkpoint(st, ckpt_dir)) return 3;
    return 0;
}

bool run_track_a_wp02_suite(MetalEngine& metal,
                            const ManifestConfig& cfg,
                            const std::string& self_exe_path,
                            const std::string& report_json_path) {
    std::vector<Wp02TestRec> results;
    results.push_back(run_w0(metal));
    results.push_back(run_w1(metal));
    results.push_back(run_w2(metal));
    results.push_back(run_w3(metal));
    results.push_back(run_w4(metal, self_exe_path, cfg.path));

    bool all_pass = true;
    std::cout << "=== EXP-0009 WP-02 ACTIVITY-FIELD TRACK A VERIFICATION ===\n";
    for (const auto& r : results) {
        std::cout << (r.passed ? "[PASS] " : "[FAIL] ") << r.id << ": " << r.detail << "\n";
        if (!r.passed) all_pass = false;
    }
    std::cout << "=== WP-02 TRACK A SUMMARY: " << (all_pass ? "100% PASS" : "FAILED") << " ===\n";

    if (!report_json_path.empty()) {
        std::ofstream ofs(report_json_path, std::ios::trunc);
        if (ofs) {
            ofs << "{\n  \"all_passed\": " << (all_pass ? "true" : "false") << ",\n  \"fixtures\": [\n";
            for (size_t i = 0; i < results.size(); ++i) {
                ofs << "    {\"id\": \"" << results[i].id << "\", \"passed\": "
                    << (results[i].passed ? "true" : "false")
                    << ", \"detail\": \"" << esc(results[i].detail) << "\"}"
                    << (i + 1 < results.size() ? "," : "") << "\n";
            }
            ofs << "  ]\n}\n";
        }
    }
    return all_pass;
}

} // namespace c3f
