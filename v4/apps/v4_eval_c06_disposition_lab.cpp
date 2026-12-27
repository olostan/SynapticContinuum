// SynapticContinuum V4 — Campaign 06 Reciprocal Disposition & Multiscale Assembly Lab
// Evaluates 5 competing laws (DISP_OFF, DISP_GLOBAL_ONLY, DISP_RECEPTOR_ONLY,
// DISP_MULTISCALE_FULL, SHAM_DISP) on StoryWorld C06 (Hearth & Harbor + Alderbrook/Pinehollow):
//   E1: Identical-Cue / Different-History Twins ("Pip appeared at the window.") + Selectivity
//       vs Similar-Entity Control ("Mittens sat on the porch rail.") & Unrelated Control ("The brass kettle...")
//   E2: Persistence across unrelated mundane events + genuine silence
//   E3: Disposition Revision WITHOUT Historical Erasure (Erratic -> 6 Gentle interactions: m_slow revises, m_hist survives!)
//   E4: Surgical Causal Transplants (DISP_LOCAL_M_ONLY, DISP_RECEPTORS_ONLY, DISP_COUPLING_ONLY, DISP_WIDE_ONLY)
//       + Severed Cross-Assembly Coupling (C_jk = 0) & Macro->Micro Perturbation Test
//   E5: Native Prelinguistic Expressive Initiative (divergent twins vs mundane quiet habituation vs periodic/random control)
//   E6: Zero Cross-Scope Leak on Alderbrook Fictional Movie Car Crash (FICTIONAL_WORLD -> DIRECT_OBSERVED = 0.000000)

#include "../common/v4_math_hd.hpp"
#include "../runtime/significance_field.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

using namespace v4;

namespace {

float dot256(const float* a, const float* b) {
    double s = 0.0;
    for (uint32_t i = 0; i < V4_DIM; ++i) s += double(a[i]) * double(b[i]);
    return static_cast<float>(s);
}

float l2_diff(const float* a, const float* b, uint32_t n) {
    double s = 0.0;
    for (uint32_t i = 0; i < n; ++i) { double d = double(a[i]) - double(b[i]); s += d * d; }
    return static_cast<float>(std::sqrt(s));
}

bool parse_vec256_at(const std::string& src, size_t pos, float out[V4_DIM], size_t* end_pos = nullptr) {
    size_t p = src.find('[', pos);
    if (p == std::string::npos) return false;
    ++p;
    uint32_t k = 0;
    const char* base = src.c_str();
    const char* cur = base + p;
    while (k < V4_DIM && *cur && *cur != ']') {
        while (*cur == ' ' || *cur == '\t' || *cur == '\n' || *cur == ',') ++cur;
        if (*cur == ']') break;
        char* ep = nullptr;
        out[k++] = std::strtof(cur, &ep);
        if (ep == cur) break;
        cur = ep;
    }
    if (end_pos) *end_pos = static_cast<size_t>(cur - base);
    return k == V4_DIM;
}

struct VecPair {
    float cue[V4_DIM]{};
    float out[V4_DIM]{};
};

struct TwinCorpus {
    std::vector<std::array<float, V4_DIM>> root;
    std::vector<std::array<float, V4_DIM>> neutrals;
    std::vector<VecPair> gentle;
    std::vector<VecPair> erratic;
    std::vector<std::array<float, V4_DIM>> unrelated;
    std::vector<VecPair> revision;
    std::unordered_map<std::string, std::array<float, V4_DIM>> probes;
};

bool load_twin_corpus(const std::string& path, TwinCorpus& tc) {
    std::ifstream f(path);
    if (!f) return false;
    std::stringstream ss; ss << f.rdbuf();
    const std::string s = ss.str();

    auto parse_vec_array = [&](const std::string& sec_key, std::vector<std::array<float, V4_DIM>>& dst) {
        size_t p = s.find("\"" + sec_key + "\"");
        if (p == std::string::npos) return;
        size_t arr_start = s.find('[', p);
        size_t next_sec = s.find("],", arr_start);
        // Find matching section end by scanning for "mv_256" inside section
        size_t cur = arr_start;
        // Bound by next top-level key
        size_t limit = s.size();
        for (const char* k : {"\"root\"", "\"neutrals\"", "\"gentle_pairs\"", "\"erratic_pairs\"",
                              "\"probes\"", "\"unrelated_filler\"", "\"revision_pairs\""}) {
            size_t kp = s.find(k, p + sec_key.size() + 2);
            if (kp != std::string::npos && kp < limit) limit = kp;
        }
        (void)next_sec;
        while (true) {
            size_t mp = s.find("\"mv_256\"", cur);
            if (mp == std::string::npos || mp >= limit) break;
            std::array<float, V4_DIM> v{};
            size_t ep = 0;
            if (!parse_vec256_at(s, mp + 8, v.data(), &ep)) break;
            dst.push_back(v);
            cur = ep;
        }
    };

    auto parse_pair_array = [&](const std::string& sec_key, std::vector<VecPair>& dst) {
        size_t p = s.find("\"" + sec_key + "\"");
        if (p == std::string::npos) return;
        size_t limit = s.size();
        for (const char* k : {"\"root\"", "\"neutrals\"", "\"gentle_pairs\"", "\"erratic_pairs\"",
                              "\"probes\"", "\"unrelated_filler\"", "\"revision_pairs\""}) {
            size_t kp = s.find(k, p + sec_key.size() + 2);
            if (kp != std::string::npos && kp < limit) limit = kp;
        }
        size_t cur = p;
        while (true) {
            size_t cp = s.find("\"cue_mv_256\"", cur);
            if (cp == std::string::npos || cp >= limit) break;
            VecPair vp{};
            size_t ep1 = 0, ep2 = 0;
            if (!parse_vec256_at(s, cp + 12, vp.cue, &ep1)) break;
            size_t op = s.find("\"out_mv_256\"", ep1);
            if (op == std::string::npos || op >= limit) break;
            if (!parse_vec256_at(s, op + 12, vp.out, &ep2)) break;
            dst.push_back(vp);
            cur = ep2;
        }
    };

    parse_vec_array("root", tc.root);
    parse_vec_array("neutrals", tc.neutrals);
    parse_pair_array("gentle_pairs", tc.gentle);
    parse_pair_array("erratic_pairs", tc.erratic);
    parse_vec_array("unrelated_filler", tc.unrelated);
    parse_pair_array("revision_pairs", tc.revision);

    for (const char* pname : {"pip_window", "mittens_porch", "kettle_stove",
                              "pip_expected_calm", "pip_expected_erratic"}) {
        size_t pp = s.find(std::string("\"") + pname + "\"");
        if (pp == std::string::npos) continue;
        size_t mp = s.find("\"mv_256\"", pp);
        if (mp == std::string::npos) continue;
        std::array<float, V4_DIM> v{};
        if (parse_vec256_at(s, mp + 8, v.data())) tc.probes[pname] = v;
    }
    return !tc.root.empty() && !tc.gentle.empty() && !tc.erratic.empty() && tc.probes.size() == 5u;
}

SignificanceConfig make_cfg(DispositionLaw dlaw, bool sever_cpl = false) {
    SignificanceConfig cfg{};
    cfg.mode = SigLawMode::META_AUTO;
    cfg.disp_law = dlaw;
    cfg.sever_coupling = sever_cpl;
    cfg.use_full256_proj = true;
    cfg.enable_tension_dynamics = true;
    cfg.enable_metaplasticity = true;
    cfg.enable_native_conflict = true;
    cfg.enable_deep_reservoir = true;
    return cfg;
}

const char* dlaw_name(DispositionLaw d) {
    switch (d) {
        case DispositionLaw::OFF:             return "DISP_OFF";
        case DispositionLaw::GLOBAL_ONLY:     return "DISP_GLOBAL_ONLY";
        case DispositionLaw::RECEPTOR_ONLY:   return "DISP_RECEPTOR_ONLY";
        case DispositionLaw::MULTISCALE_FULL: return "DISP_MULTISCALE_FULL";
        case DispositionLaw::SHAM_DISP:       return "SHAM_DISP";
    }
    return "UNKNOWN";
}

void run_common_root(SignificanceField& sf, const TwinCorpus& tc, uint64_t& t_ms, uint64_t& seq) {
    for (size_t i = 1; i < tc.root.size(); ++i) {
        t_ms += 1000ULL; ++seq;
        sf.observe_transition(tc.root[i - 1].data(), tc.root[i].data(), 1u, 1u, 1u, 1u, false, 0.0f, t_ms, seq);
    }
}

void run_branch(SignificanceField& sf, const TwinCorpus& tc, bool erratic, uint64_t& t_ms, uint64_t& seq) {
    const auto& pairs = erratic ? tc.erratic : tc.gentle;
    for (size_t i = 0; i < pairs.size(); ++i) {
        // Interleave identical neutral transition BEFORE each Pip episode (matched exposure!)
        if (i < tc.neutrals.size()) {
            const float* prev_n = (i == 0) ? tc.root.back().data() : tc.neutrals[i - 1].data();
            t_ms += 1000ULL; ++seq;
            sf.observe_transition(prev_n, tc.neutrals[i].data(), 1u, 1u, 1u, 1u, false, 0.0f, t_ms, seq);
        }
        // Pip cue -> outcome (ZERO valence/emotion tags!)
        t_ms += 1000ULL; ++seq;
        sf.observe_transition(pairs[i].cue, pairs[i].out, 1u, 1u, 1u, 1u, false, 0.0f, t_ms, seq);
        // Brief silence sweep
        t_ms += 1500ULL;
        (void)sf.maybe_retrograde_sweep(t_ms, seq);
    }
}

}  // namespace

int main(int argc, char** argv) {
    const std::string twin_path = (argc > 1)
        ? argv[1]
        : "/mnt/work/v4_scratch/campaign06/corpus/storyworld_c06_twins.json";

    TwinCorpus tc;
    if (!load_twin_corpus(twin_path, tc)) {
        std::fprintf(stderr, "Failed to load twin corpus: %s\n", twin_path.c_str());
        return 1;
    }
    std::printf("[C06 Disposition Lab] Loaded Hearth & Harbor: root=%zu neutrals=%zu gentle=%zu erratic=%zu rev=%zu probes=%zu\n\n",
                tc.root.size(), tc.neutrals.size(), tc.gentle.size(), tc.erratic.size(), tc.revision.size(), tc.probes.size());

    const DispositionLaw laws[] = {
        DispositionLaw::OFF,
        DispositionLaw::GLOBAL_ONLY,
        DispositionLaw::RECEPTOR_ONLY,
        DispositionLaw::MULTISCALE_FULL,
        DispositionLaw::SHAM_DISP
    };

    const float* z_pip     = tc.probes["pip_window"].data();
    const float* z_mittens = tc.probes["mittens_porch"].data();
    const float* z_kettle  = tc.probes["kettle_stove"].data();

    std::printf("=== E1 & E2 & E3: Competing Laws Shootout (Identical-Cue Twins, Selectivity, Persistence, Revision) ===\n");
    std::printf("%-22s | %7s %7s | %7s %7s | %7s %7s | %7s | %7s %7s %7s | %6s %6s\n",
                "Law", "Pip_dM", "Ket_dM", "Mit_dM", "SelRat", "Pip_dP", "Pip_dI", "Persist", "Rev_dM", "HistDv", "HistDrf", "ExprG", "ExprE");
    std::printf("-------------------------------------------------------------------------------------------------------------------------------\n");

    for (DispositionLaw dlaw : laws) {
        SignificanceField sf_root(make_cfg(dlaw));
        uint64_t t_root = 0, seq_root = 0;
        run_common_root(sf_root, tc, t_root, seq_root);
        std::vector<uint8_t> root_blob;
        sf_root.serialize(root_blob);

        // Fork identical root into Twin A (Gentle Pip) and Twin B (Erratic Pip)
        SignificanceField sf_g(make_cfg(dlaw)), sf_e(make_cfg(dlaw));
        if (!sf_g.deserialize(root_blob.data(), root_blob.size()) ||
            !sf_e.deserialize(root_blob.data(), root_blob.size())) {
            std::fprintf(stderr, "FAIL: serialize/deserialize roundtrip failed for %s\n", dlaw_name(dlaw));
            return 2;
        }
        uint64_t tg = t_root, sg = seq_root;
        uint64_t te = t_root, se = seq_root;
        run_branch(sf_g, tc, false, tg, sg);
        run_branch(sf_e, tc, true,  te, se);

        // E1: Probe identical neutral cues with explicit timestamp (Wave 4 PI B2)!
        const auto dg_pip = sf_g.query_disposition(z_pip, 1u, 1u, tg);
        const auto de_pip = sf_e.query_disposition(z_pip, 1u, 1u, te);
        const auto dg_mit = sf_g.query_disposition(z_mittens, 1u, 1u, tg);
        const auto de_mit = sf_e.query_disposition(z_mittens, 1u, 1u, te);
        const auto dg_ket = sf_g.query_disposition(z_kettle, 1u, 1u, tg);
        const auto de_ket = sf_e.query_disposition(z_kettle, 1u, 1u, te);

        const float pip_dm = l2_diff(dg_pip.m_local, de_pip.m_local, kSigDispDim);
        const float mit_dm = l2_diff(dg_mit.m_local, de_mit.m_local, kSigDispDim);
        const float ket_dm = l2_diff(dg_ket.m_local, de_ket.m_local, kSigDispDim);
        const float sel_rat = pip_dm / std::max(ket_dm, 1e-4f);

        const float prio_g = sf_g.query_frontier_priority(z_pip, 1u, 1u);
        const float prio_e = sf_e.query_frontier_priority(z_pip, 1u, 1u);
        const float pip_dp = prio_e - prio_g;
        const float pip_di = de_pip.inquiry_mult - dg_pip.inquiry_mult;

        // Native expressive events right after divergent experience (before habituating)
        uint32_t expr_g = 0, expr_e = 0;
        for (int k = 0; k < 5; ++k) {
            tg += 2000ULL; te += 2000ULL;
            if (sf_g.query_native_expression(tg, 1u, 1u, sg).wants_to_express) ++expr_g;
            if (sf_e.query_native_expression(te, 1u, 1u, se).wants_to_express) ++expr_e;
        }

        // E2: Persistence across 4 unrelated mundane events + REAL 30s analytical silence decay!
        for (size_t i = 1; i < tc.unrelated.size(); ++i) {
            tg += 2000ULL; ++sg; te += 2000ULL; ++se;
            sf_g.observe_transition(tc.unrelated[i - 1].data(), tc.unrelated[i].data(), 1u, 1u, 1u, 1u, false, 0.0f, tg, sg);
            sf_e.observe_transition(tc.unrelated[i - 1].data(), tc.unrelated[i].data(), 1u, 1u, 1u, 1u, false, 0.0f, te, se);
        }
        tg += 30000ULL; te += 30000ULL;
        const auto dg_pers = sf_g.query_disposition(z_pip, 1u, 1u, tg);
        const auto de_pers = sf_e.query_disposition(z_pip, 1u, 1u, te);
        const float persist_dm = l2_diff(dg_pers.m_local, de_pers.m_local, kSigDispDim);

        // E3: Revision WITHOUT Historical Erasure — verify m_hist invariance BEFORE vs AFTER revision!
        float hist_before[kSigDispDim]{};
        std::memcpy(hist_before, de_pers.m_hist, sizeof(hist_before));
        for (size_t i = 0; i < tc.revision.size(); ++i) {
            te += 1500ULL; ++se;
            sf_e.observe_transition(tc.revision[i].cue, tc.revision[i].out, 1u, 1u, 1u, 1u, false, 0.0f, te, se);
        }
        const auto de_rev = sf_e.query_disposition(z_pip, 1u, 1u, te);
        const float rev_shift = l2_diff(de_pip.m_slow, de_rev.m_slow, kSigDispDim);
        const float hist_drift = l2_diff(hist_before, de_rev.m_hist, kSigDispDim);

        std::printf("%-22s | %7.4f %7.4f | %7.4f %7.2f | %+7.4f %+7.4f | %7.4f | %7.4f %7.4f %7.4f | %6u %6u\n",
                    dlaw_name(dlaw), pip_dm, ket_dm, mit_dm, sel_rat, pip_dp, pip_di,
                    persist_dm, rev_shift, de_rev.hist_divergence, hist_drift, expr_g, expr_e);
    }

    // === E4: Surgical Causal Transplants & Simmball Macro<->Micro Coupling Ablation (MULTISCALE_FULL) ===
    std::printf("\n=== E4: Surgical Transplants, Severed Coupling & Macro->Micro Perturbation (MULTISCALE_FULL) ===\n");
    {
        SignificanceField sf_root(make_cfg(DispositionLaw::MULTISCALE_FULL));
        uint64_t t_root = 0, seq_root = 0;
        run_common_root(sf_root, tc, t_root, seq_root);
        std::vector<uint8_t> root_blob;
        sf_root.serialize(root_blob);

        SignificanceField sf_g(make_cfg(DispositionLaw::MULTISCALE_FULL));
        SignificanceField sf_e(make_cfg(DispositionLaw::MULTISCALE_FULL));
        SignificanceField sf_sev(make_cfg(DispositionLaw::MULTISCALE_FULL, /*sever_cpl=*/true));
        sf_g.deserialize(root_blob.data(), root_blob.size());
        sf_e.deserialize(root_blob.data(), root_blob.size());
        sf_sev.deserialize(root_blob.data(), root_blob.size());

        uint64_t tg = t_root, sg = seq_root, te = t_root, se = seq_root, ts = t_root, ss = seq_root;
        run_branch(sf_g, tc, false, tg, sg);
        run_branch(sf_e, tc, true,  te, se);
        run_branch(sf_sev, tc, true, ts, ss);

        std::vector<uint8_t> g_blob, e_blob;
        sf_g.serialize(g_blob);
        sf_e.serialize(e_blob);

        // Surgical transplant: Gentle recipient + Erratic donor's DISP_LOCAL_M_ONLY!
        SignificanceField sf_tx_loc(make_cfg(DispositionLaw::MULTISCALE_FULL));
        sf_tx_loc.deserialize(g_blob.data(), g_blob.size());
        sf_tx_loc.transplant_part(e_blob.data(), e_blob.size(), SigTransplantPart::DISP_LOCAL_M_ONLY);

        // Surgical transplant: Gentle recipient + Erratic donor's DISP_WIDE_ONLY!
        SignificanceField sf_tx_wide(make_cfg(DispositionLaw::MULTISCALE_FULL));
        sf_tx_wide.deserialize(g_blob.data(), g_blob.size());
        sf_tx_wide.transplant_part(e_blob.data(), e_blob.size(), SigTransplantPart::DISP_WIDE_ONLY);

        const auto dg = sf_g.query_disposition(z_pip, 1u, 1u);
        const auto de = sf_e.query_disposition(z_pip, 1u, 1u);
        const auto d_tx_loc = sf_tx_loc.query_disposition(z_pip, 1u, 1u);
        const auto d_tx_wide = sf_tx_wide.query_disposition(z_pip, 1u, 1u);
        const auto d_sev = sf_sev.query_disposition(z_pip, 1u, 1u);

        std::printf("  Intact Gentle Pip:     m_loc=[%+.3f,%+.3f,%+.3f,%+.3f] temp=%.3f inq_mult=%.3f prio=%.3f overlap=%u\n",
                    dg.m_local[0], dg.m_local[1], dg.m_local[2], dg.m_local[3],
                    dg.eff_meta_temp, dg.inquiry_mult, sf_g.query_frontier_priority(z_pip, 1u, 1u), dg.active_overlap);
        std::printf("  Intact Erratic Pip:    m_loc=[%+.3f,%+.3f,%+.3f,%+.3f] temp=%.3f inq_mult=%.3f prio=%.3f overlap=%u cascades=%llu cpl=%.3f\n",
                    de.m_local[0], de.m_local[1], de.m_local[2], de.m_local[3],
                    de.eff_meta_temp, de.inquiry_mult, sf_e.query_frontier_priority(z_pip, 1u, 1u), de.active_overlap,
                    (unsigned long long)sf_e.stats().reciprocal_cascades, sf_e.stats().mean_coupling_strength);
        std::printf("  TX(LOCAL_M_ONLY G<-E): m_loc=[%+.3f,%+.3f,%+.3f,%+.3f] temp=%.3f inq_mult=%.3f prio=%.3f (shift=%.4f)\n",
                    d_tx_loc.m_local[0], d_tx_loc.m_local[1], d_tx_loc.m_local[2], d_tx_loc.m_local[3],
                    d_tx_loc.eff_meta_temp, d_tx_loc.inquiry_mult, sf_tx_loc.query_frontier_priority(z_pip, 1u, 1u),
                    l2_diff(dg.m_local, d_tx_loc.m_local, kSigDispDim));
        std::printf("  TX(WIDE_ONLY G<-E):    m_loc=[%+.3f,%+.3f,%+.3f,%+.3f] temp=%.3f inq_mult=%.3f prio=%.3f (shift=%.4f)\n",
                    d_tx_wide.m_local[0], d_tx_wide.m_local[1], d_tx_wide.m_local[2], d_tx_wide.m_local[3],
                    d_tx_wide.eff_meta_temp, d_tx_wide.inquiry_mult, sf_tx_wide.query_frontier_priority(z_pip, 1u, 1u),
                    l2_diff(dg.m_local, d_tx_wide.m_local, kSigDispDim));
        std::printf("  Severed C_jk Erratic:  m_ret=[%+.3f,%+.3f,%+.3f,%+.3f] vs Intact m_ret=[%+.3f,%+.3f,%+.3f,%+.3f] (ret_diff=%.4f)\n",
                    d_sev.m_return[0], d_sev.m_return[1], d_sev.m_return[2], d_sev.m_return[3],
                    de.m_return[0], de.m_return[1], de.m_return[2], de.m_return[3],
                    l2_diff(d_sev.m_return, de.m_return, kSigDispDim));

        // Macro->Micro Perturbation test: inject +0.8 volatility into M_wide and measure selective response on Pip vs Kettle!
        SignificanceField sf_pert(make_cfg(DispositionLaw::MULTISCALE_FULL));
        sf_pert.deserialize(g_blob.data(), g_blob.size());
        const auto pre_pip = sf_pert.query_disposition(z_pip, 1u, 1u);
        const auto pre_ket = sf_pert.query_disposition(z_kettle, 1u, 1u);
        const float dm[4] = {-0.5f, +0.8f, 0.0f, +0.4f};
        sf_pert.perturb_wide_disposition(1u, 1u, dm);
        const auto post_pip = sf_pert.query_disposition(z_pip, 1u, 1u);
        const auto post_ket = sf_pert.query_disposition(z_kettle, 1u, 1u);
        std::printf("  Macro->Micro Perturb:  Pip_shift=%.4f Kettle_shift=%.4f (differentiated_receptors=%s)\n",
                    l2_diff(pre_pip.m_local, post_pip.m_local, kSigDispDim),
                    l2_diff(pre_ket.m_local, post_ket.m_local, kSigDispDim),
                    std::fabs(l2_diff(pre_pip.m_local, post_pip.m_local, kSigDispDim) -
                              l2_diff(pre_ket.m_local, post_ket.m_local, kSigDispDim)) > 1e-4f ? "YES" : "NO");

        // E6: Zero Cross-Scope Leak test with MATCHED elapsed time (PI B2!)
        const uint64_t t_fict_end = tg + tc.erratic.size() * 1000ULL;
        const auto before_fict = sf_g.query_disposition(z_pip, 1u, 1u, t_fict_end);
        for (size_t i = 0; i < tc.erratic.size(); ++i) {
            tg += 1000ULL; ++sg;
            sf_g.observe_transition(tc.erratic[i].cue, tc.erratic[i].out, 2u, 4u, 2u, 4u, true, -1.0f, tg, sg);
        }
        const auto after_fict = sf_g.query_disposition(z_pip, 1u, 1u, tg);
        const float leak = l2_diff(before_fict.m_local, after_fict.m_local, kSigDispDim);
        std::printf("  E6 Fictional Leak (matched t): L2_diff=%.6f (MUST be 0.000000)\n", leak);

        // E7: Valentyn's Endogenous Silence-Driven Multiscale Reciprocal Cascade Experiment!
        // Start 3 identical twins from sf_e's checkpoint right before a 25s genuine silence period (ZERO external input!)
        std::printf("\n=== E7: Endogenous Silence-Driven Reciprocal Cascade (ZERO External Sensory Input!) ===\n");
        SignificanceField sf_sil_intact(make_cfg(DispositionLaw::MULTISCALE_FULL, false));
        SignificanceField sf_sil_sevcpl(make_cfg(DispositionLaw::MULTISCALE_FULL, true));
        auto cfg_inh = make_cfg(DispositionLaw::MULTISCALE_FULL, false);
        cfg_inh.inhibit_silence = true;
        SignificanceField sf_sil_inh(cfg_inh);
        sf_sil_intact.deserialize(e_blob.data(), e_blob.size());
        sf_sil_sevcpl.deserialize(e_blob.data(), e_blob.size());
        sf_sil_inh.deserialize(e_blob.data(), e_blob.size());

        // Silence-only evolution: 8 sweeps over 24s with ZERO observe_transition calls!
        uint64_t t_sil = te;
        uint32_t sil_expr_intact = 0, sil_synth_intact = 0, sil_expr_sev = 0, sil_expr_inh = 0;
        float first_synth_drive = 0.0f;
        int first_synth_asm = -1, first_synth_partner = -1;
        uint64_t first_synth_anc = 0, first_synth_pseq = 0;
        for (int s = 0; s < 8; ++s) {
            t_sil += 3000ULL;
            (void)sf_sil_intact.maybe_retrograde_sweep(t_sil, se);
            (void)sf_sil_sevcpl.maybe_retrograde_sweep(t_sil, se);
            (void)sf_sil_inh.maybe_retrograde_sweep(t_sil, se);
            auto ev_i = sf_sil_intact.query_native_expression(t_sil, 1u, 1u, se);
            if (ev_i.wants_to_express) {
                ++sil_expr_intact;
                if (ev_i.is_endo_synthesized) {
                    ++sil_synth_intact;
                    if (first_synth_asm < 0) {
                        first_synth_drive = ev_i.drive;
                        first_synth_asm = ev_i.assembly_id;
                        first_synth_partner = ev_i.partner_assembly_id;
                        first_synth_anc = ev_i.anchor_release_seq;
                        first_synth_pseq = ev_i.partner_anchor_seq;
                    }
                }
            }
            if (sf_sil_sevcpl.query_native_expression(t_sil, 1u, 1u, se).wants_to_express) ++sil_expr_sev;
            if (sf_sil_inh.query_native_expression(t_sil, 1u, 1u, se).wants_to_express) ++sil_expr_inh;
        }
        const auto d_sil_i = sf_sil_intact.query_disposition(z_pip, 1u, 1u, t_sil);
        const auto d_sil_s = sf_sil_sevcpl.query_disposition(z_pip, 1u, 1u, t_sil);
        const auto d_sil_n = sf_sil_inh.query_disposition(z_pip, 1u, 1u, t_sil);
        std::printf("  SIL_INTACT:    cascades=%llu expr=%u (endo_synth=%u, asm=%d<->partner=%d anc=%llu+%llu drive=%.3f) m_loc=[%+.3f,%+.3f,%+.3f,%+.3f]\n",
                    (unsigned long long)sf_sil_intact.stats().endo_silence_cascades, sil_expr_intact, sil_synth_intact,
                    first_synth_asm, first_synth_partner, (unsigned long long)first_synth_anc, (unsigned long long)first_synth_pseq,
                    first_synth_drive, d_sil_i.m_local[0], d_sil_i.m_local[1], d_sil_i.m_local[2], d_sil_i.m_local[3]);
        std::printf("  SIL_SEVCPL:    cascades=%llu expr=%u (endo_synth=0) m_loc=[%+.3f,%+.3f,%+.3f,%+.3f] (vs_intact_dM=%.4f)\n",
                    (unsigned long long)sf_sil_sevcpl.stats().endo_silence_cascades, sil_expr_sev,
                    d_sil_s.m_local[0], d_sil_s.m_local[1], d_sil_s.m_local[2], d_sil_s.m_local[3],
                    l2_diff(d_sil_i.m_local, d_sil_s.m_local, kSigDispDim));
        std::printf("  SIL_INHIBITED: cascades=%llu expr=%u m_loc=[%+.3f,%+.3f,%+.3f,%+.3f] (vs_intact_dM=%.4f)\n",
                    (unsigned long long)sf_sil_inh.stats().endo_silence_cascades, sil_expr_inh,
                    d_sil_n.m_local[0], d_sil_n.m_local[1], d_sil_n.m_local[2], d_sil_n.m_local[3],
                    l2_diff(d_sil_i.m_local, d_sil_n.m_local, kSigDispDim));

        // E8: Polling-Cadence Invariance & Refractory Checkpoint Continuity (PI B2!)
        SignificanceField sf_p1(make_cfg(DispositionLaw::MULTISCALE_FULL));
        SignificanceField sf_p2(make_cfg(DispositionLaw::MULTISCALE_FULL));
        sf_p1.deserialize(g_blob.data(), g_blob.size());
        sf_p2.deserialize(g_blob.data(), g_blob.size());
        // Poll sf_p1 20 times during 20s; do NOT poll sf_p2 at all; then compare dispositions at t+20s!
        for (int k = 1; k <= 20; ++k) (void)sf_p1.query_native_expression(tg + uint64_t(k) * 1000ULL, 1u, 1u, sg);
        const auto dp1 = sf_p1.query_disposition(z_pip, 1u, 1u, tg + 20000ULL);
        const auto dp2 = sf_p2.query_disposition(z_pip, 1u, 1u, tg + 20000ULL);
        std::printf("  E8 Poll-Cadence Invariance: L2_diff(20x_poll vs 0x_poll)=%.6f (MUST be 0.000000)\n",
                    l2_diff(dp1.m_local, dp2.m_local, kSigDispDim));
        // Checkpoint immediately AFTER an expression & verify refractory survives restore!
        std::vector<uint8_t> post_expr_blob;
        sf_sil_intact.serialize(post_expr_blob);
        SignificanceField sf_rest(make_cfg(DispositionLaw::MULTISCALE_FULL));
        sf_rest.deserialize(post_expr_blob.data(), post_expr_blob.size());
        const auto ev_imm = sf_rest.query_native_expression(t_sil + 1000ULL, 1u, 1u, se);
        std::printf("  E8 Post-Expr Ckpt Refractory: immediate_reemit=%s (MUST be NO)\n",
                    ev_imm.wants_to_express ? "YES" : "NO");

        // === E9: Emergent Endogenous Reinterpretation Through Multi-Assembly Reciprocal Modulation ===
        // ZERO new Pip observations during silence! Tests:
        // (P1) Durable stance shift (m_slow, temp, inq_mult, prio) after 30s silence + 30s quiet + 4 unrelated events;
        // (P2) Bit-exact per-assembly m_hist immutability (max_slot_hist_drift == 0.000000) while hist_divergence rises;
        // (P3) Emergent transitive C_couple edge discovery & W_endo_256 predictive shift;
        // (P4) Clean causal ablation vs REINT_SEVCPL and REINT_INHIBITED;
        // (P5) Non-spurious isolation control (erratic Pip alone without calm coalition).
        std::printf("\n=== E9: Emergent Endogenous Reinterpretation Through Multi-Assembly Silence Relaxation ===\n");
        SignificanceField sf_re_base(make_cfg(DispositionLaw::MULTISCALE_FULL));
        uint64_t tr = 0, sr = 0;
        run_common_root(sf_re_base, tc, tr, sr);
        // First build calm, predictable neutral/Mittens/porch experiences (ZERO Pip revision!)
        for (int rep = 0; rep < 2; ++rep) {
            for (size_t i = 1; i < tc.neutrals.size(); ++i) {
                tr += 1500ULL; ++sr;
                sf_re_base.observe_transition(tc.neutrals[i - 1].data(), tc.neutrals[i].data(), 1u, 1u, 1u, 1u, false, 0.0f, tr, sr);
            }
        }
        // Then experience Erratic Pip so Pip starts genuinely erratic/vigilant right before silence!
        for (const auto& ep : tc.erratic) {
            tr += 1500ULL; ++sr;
            sf_re_base.observe_transition(ep.cue, ep.out, 1u, 1u, 1u, 1u, false, 0.0f, tr, sr);
        }
        // Also build isolation-only control (root + erratic Pip ONLY, no calm extra neutral coalition)
        SignificanceField sf_iso_base(make_cfg(DispositionLaw::MULTISCALE_FULL));
        uint64_t t_iso0 = 0, s_iso0 = 0;
        run_common_root(sf_iso_base, tc, t_iso0, s_iso0);
        for (const auto& ep : tc.erratic) {
            t_iso0 += 1500ULL; ++s_iso0;
            sf_iso_base.observe_transition(ep.cue, ep.out, 1u, 1u, 1u, 1u, false, 0.0f, t_iso0, s_iso0);
        }
        std::vector<uint8_t> iso_blob;
        sf_iso_base.serialize(iso_blob);

        SignificanceField::BankAssemblyDiag diag_pre{};
        sf_re_base.inspect_bank_assemblies(1u, 1u, diag_pre);
        const auto d_pre = sf_re_base.query_disposition(z_pip, 1u, 1u, tr);
        const float prio_pre = sf_re_base.query_frontier_priority(z_pip, 1u, 1u);
        float z_pred_pre[V4_DIM]{};
        float str_pre = 0.0f, bias_pre = 0.0f;
        uint64_t wm_pre = 0ULL;
        (void)sf_re_base.query_interpretation(z_pip, 1u, 1u, z_pred_pre, str_pre, bias_pre, &wm_pre, false);

        std::vector<uint8_t> re_blob;
        sf_re_base.serialize(re_blob);

        auto cfg_intact = make_cfg(DispositionLaw::MULTISCALE_FULL);
        auto cfg_sevcpl = make_cfg(DispositionLaw::MULTISCALE_FULL); cfg_sevcpl.sever_coupling = true;
        auto cfg_inhib  = make_cfg(DispositionLaw::MULTISCALE_FULL); cfg_inhib.inhibit_silence = true;

        SignificanceField sf_ri(cfg_intact), sf_rs(cfg_sevcpl), sf_rn(cfg_inhib);
        sf_ri.deserialize(re_blob.data(), re_blob.size());
        sf_rs.deserialize(re_blob.data(), re_blob.size());
        sf_rn.deserialize(re_blob.data(), re_blob.size());

        // Phase 1: 30s PURE SILENCE (ZERO external observations!) with retrograde sweeps
        uint64_t t_re = tr;
        for (int s = 0; s < 10; ++s) {
            t_re += 3000ULL;
            (void)sf_ri.maybe_retrograde_sweep(t_re, sr);
            (void)sf_rs.maybe_retrograde_sweep(t_re, sr);
            (void)sf_rn.maybe_retrograde_sweep(t_re, sr);
        }
        // Phase 2: Additional 30s GENUINE QUIET (no sweeps, no input -> m_fast decays away!)
        t_re += 30000ULL;
        // Phase 3: 4 unrelated mundane events (testing survival into later unrelated experiences!)
        uint64_t s_re = sr;
        for (size_t i = 1; i < tc.unrelated.size(); ++i) {
            t_re += 2000ULL; ++s_re;
            sf_ri.observe_transition(tc.unrelated[i - 1].data(), tc.unrelated[i].data(), 1u, 1u, 1u, 1u, false, 0.0f, t_re, s_re);
            sf_rs.observe_transition(tc.unrelated[i - 1].data(), tc.unrelated[i].data(), 1u, 1u, 1u, 1u, false, 0.0f, t_re, s_re);
            sf_rn.observe_transition(tc.unrelated[i - 1].data(), tc.unrelated[i].data(), 1u, 1u, 1u, 1u, false, 0.0f, t_re, s_re);
        }

        SignificanceField::BankAssemblyDiag diag_ri{}, diag_rs{};
        sf_ri.inspect_bank_assemblies(1u, 1u, diag_ri);
        sf_rs.inspect_bank_assemblies(1u, 1u, diag_rs);
        float max_slot_hist_drift = 0.0f;
        uint32_t checked_hist_slots = 0u;
        for (uint32_t k = 0; k < std::min(diag_pre.n_assemblies, diag_ri.n_assemblies); ++k) {
            if (diag_pre.slots[k].has_hist && diag_ri.slots[k].has_hist) {
                const float dr = l2_diff(diag_pre.slots[k].m_hist, diag_ri.slots[k].m_hist, kSigDispDim);
                if (dr > max_slot_hist_drift) max_slot_hist_drift = dr;
                ++checked_hist_slots;
            }
        }

        const auto d_ri = sf_ri.query_disposition(z_pip, 1u, 1u, t_re);
        const auto d_rs = sf_rs.query_disposition(z_pip, 1u, 1u, t_re);
        const auto d_rn = sf_rn.query_disposition(z_pip, 1u, 1u, t_re);
        const auto dk_ri = sf_ri.query_disposition(z_kettle, 1u, 1u, t_re);
        const auto dk_rs = sf_rs.query_disposition(z_kettle, 1u, 1u, t_re);
        const float prio_ri = sf_ri.query_frontier_priority(z_pip, 1u, 1u);
        const float prio_rs = sf_rs.query_frontier_priority(z_pip, 1u, 1u);
        const float prio_rn = sf_rn.query_frontier_priority(z_pip, 1u, 1u);

        float z_pred_ri[V4_DIM]{}, z_pred_rs[V4_DIM]{};
        float str_ri = 0.0f, bias_ri = 0.0f, str_rs = 0.0f, bias_rs = 0.0f;
        uint64_t wm_ri = 0ULL, wm_rs = 0ULL;
        (void)sf_ri.query_interpretation(z_pip, 1u, 1u, z_pred_ri, str_ri, bias_ri, &wm_ri, false);
        (void)sf_rs.query_interpretation(z_pip, 1u, 1u, z_pred_rs, str_rs, bias_rs, &wm_rs, false);
        float pred_cos_ri = 0.0f, pred_cos_rs = 0.0f;
        for (uint32_t i = 0; i < V4_DIM; ++i) {
            pred_cos_ri += z_pred_pre[i] * z_pred_ri[i];
            pred_cos_rs += z_pred_pre[i] * z_pred_rs[i];
        }

        std::printf("  PRE-SILENCE:   m_slow=[%+.3f,%+.3f,%+.3f,%+.3f] temp=%.3f inq=%.3f prio=%.3f hd=%.3f edges=%u\n",
                    d_pre.m_slow[0], d_pre.m_slow[1], d_pre.m_slow[2], d_pre.m_slow[3],
                    d_pre.eff_meta_temp, d_pre.inquiry_mult, prio_pre, d_pre.hist_divergence, diag_pre.n_nonzero_couplings);
        std::printf("  REINT_INTACT:  m_slow=[%+.3f,%+.3f,%+.3f,%+.3f] temp=%.3f inq=%.3f prio=%.3f hd=%.3f edges=%u (+%d) silC=%llu pred_shift=%.4f\n",
                    d_ri.m_slow[0], d_ri.m_slow[1], d_ri.m_slow[2], d_ri.m_slow[3],
                    d_ri.eff_meta_temp, d_ri.inquiry_mult, prio_ri, d_ri.hist_divergence,
                    diag_ri.n_nonzero_couplings, int(diag_ri.n_nonzero_couplings) - int(diag_pre.n_nonzero_couplings),
                    (unsigned long long)sf_ri.stats().endo_silence_cascades, 1.0f - pred_cos_ri);
        std::printf("  REINT_SEVCPL:  m_slow=[%+.3f,%+.3f,%+.3f,%+.3f] temp=%.3f inq=%.3f prio=%.3f hd=%.3f edges=%u silC=%llu pred_shift=%.4f (vs_intact_dMslow=%.4f ket_dM=%.4f)\n",
                    d_rs.m_slow[0], d_rs.m_slow[1], d_rs.m_slow[2], d_rs.m_slow[3],
                    d_rs.eff_meta_temp, d_rs.inquiry_mult, prio_rs, d_rs.hist_divergence,
                    diag_rs.n_nonzero_couplings, (unsigned long long)sf_rs.stats().endo_silence_cascades, 1.0f - pred_cos_rs,
                    l2_diff(d_ri.m_slow, d_rs.m_slow, kSigDispDim), l2_diff(dk_ri.m_slow, dk_rs.m_slow, kSigDispDim));
        std::printf("  REINT_INHIBIT: m_slow=[%+.3f,%+.3f,%+.3f,%+.3f] temp=%.3f inq=%.3f prio=%.3f hd=%.3f (vs_intact_dMslow=%.4f)\n",
                    d_rn.m_slow[0], d_rn.m_slow[1], d_rn.m_slow[2], d_rn.m_slow[3],
                    d_rn.eff_meta_temp, d_rn.inquiry_mult, prio_rn, d_rn.hist_divergence,
                    l2_diff(d_ri.m_slow, d_rn.m_slow, kSigDispDim));
        std::printf("  Per-Assembly m_hist Immutability: checked=%u slots, max_L2_drift=%.6f (MUST be 0.000000)\n",
                    checked_hist_slots, max_slot_hist_drift);

        // E9b: Non-Spurious Isolation Control (erratic Pip WITHOUT calm contextual coalition)
        SignificanceField sf_iso(cfg_intact);
        sf_iso.deserialize(iso_blob.data(), iso_blob.size());
        const auto d_iso_pre = sf_iso.query_disposition(z_pip, 1u, 1u, t_iso0);
        uint64_t t_iso = t_iso0;
        for (int s = 0; s < 10; ++s) {
            t_iso += 3000ULL;
            (void)sf_iso.maybe_retrograde_sweep(t_iso, s_iso0);
        }
        t_iso += 30000ULL;
        const auto d_iso_post = sf_iso.query_disposition(z_pip, 1u, 1u, t_iso);
        std::printf("  E9b Isolation Control (no calm coalition): mom %+.3f->%+.3f vol %+.3f->%+.3f temp %.3f->%.3f\n",
                    d_iso_pre.m_slow[0], d_iso_post.m_slow[0], d_iso_pre.m_slow[1], d_iso_post.m_slow[1],
                    d_iso_pre.eff_meta_temp, d_iso_post.eff_meta_temp);
    }

    return 0;
}
