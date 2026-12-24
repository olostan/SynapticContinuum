// SynapticContinuum V4 — Campaign 04 Real-Language EG2 Narrative Dilemma Evaluator.
// Evaluates runtime/significance_field.cpp directly on actual authored real-language EG2 stories
// from v4_world_dev_c04_eg2.bin (640 train_dev + 128 completely disjoint holdout_c04).
//
// Tests 3 real-language Charter #107 dilemmas across train_dev AND holdout_c04:
//   1. RETRO_REVAL: Real-language delayed contradiction -> silence -> spontaneous celebrant revival
//      and downstream interpretation shift on non-verbatim probe (vs foil, INHIBIT_SILENCE, SHAM_CMOD).
//   2. SAME_CUE_DIFF_HIST: Identical ambiguous real-language cue under opposite acquired concerns +
//      equal-salience unrelated distractor (signed selectivity flip & distractor immunity).
//   3. SCOPE_DEPICT_GUARD: Real-language DEPICTED_MEDIA disaster vs DIRECT_OBSERVED own entity
//      (0.0 leakage into DIRECT, full retention inside DEPICTED).

#include "../common/v4_math_hd.hpp"
#include "../runtime/significance_field.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <vector>

using namespace v4;

namespace {

struct C04Item {
    int id = 0;
    std::string split;
    std::string dilemma;
    std::string pair_id;
    std::string branch;
    int scope_code = 1;
    int is_revision = 0;
    int revision_target_idx = -1;
    int is_silence = 0;
    float z[V4_DIM]{};
};

bool load_c04_corpus(const std::string& json_path, const std::string& bin_path,
                     std::vector<C04Item>& items, float mu_all[V4_DIM]) {
    std::ifstream jf(json_path);
    if (!jf) return false;
    std::string s((std::istreambuf_iterator<char>(jf)), std::istreambuf_iterator<char>());
    items.clear();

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
            else if (s[cb] == '}') { if (--depth == 0) break; }
        }
        if (depth != 0) break;
        std::string blk = s.substr(ob, cb - ob + 1);
        C04Item it{};
        it.id = get_int(blk, "id", 0);
        it.split = get_str(blk, "split");
        it.dilemma = get_str(blk, "c04_dilemma");
        it.pair_id = get_str(blk, "c04_pair_id");
        it.branch = get_str(blk, "c04_branch");
        it.scope_code = get_int(blk, "scope_kind_code", 1);
        it.is_revision = get_int(blk, "is_revision", 0);
        it.revision_target_idx = get_int(blk, "revision_target_idx", -1);
        it.is_silence = get_int(blk, "is_silence", 0);
        items.push_back(std::move(it));
        pos = cb + 1;
    }

    std::ifstream bf(bin_path, std::ios::binary);
    if (!bf) return false;
    uint32_t n = 0, src_dim = 0;
    bf.read(reinterpret_cast<char*>(&n), 4);
    bf.read(reinterpret_cast<char*>(&src_dim), 4);
    if (!bf || n != items.size() || src_dim < V4_DIM) return false;
    std::vector<float> raw(static_cast<size_t>(n) * src_dim);
    bf.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(raw.size() * sizeof(float)));
    if (!bf) return false;

    std::memset(mu_all, 0, sizeof(float) * V4_DIM);
    for (uint32_t i = 0; i < n; ++i) {
        std::memcpy(items[i].z, raw.data() + static_cast<size_t>(i) * src_dim, sizeof(float) * V4_DIM);
        v4_normalize_safe(items[i].z, items[i].z, V4_DIM);
        for (uint32_t d = 0; d < V4_DIM; ++d) mu_all[d] += items[i].z[d];
    }
    for (uint32_t d = 0; d < V4_DIM; ++d) mu_all[d] /= static_cast<float>(n);
    return true;
}

float ccos(const float* a, const float* b, const float* mu) {
    float ca[V4_DIM], cb[V4_DIM];
    for (uint32_t d = 0; d < V4_DIM; ++d) { ca[d] = a[d] - mu[d]; cb[d] = b[d] - mu[d]; }
    v4_normalize_safe(ca, ca, V4_DIM);
    v4_normalize_safe(cb, cb, V4_DIM);
    return v4_vec_dot(ca, cb, V4_DIM);
}

void eval_split(const std::string& split_name, const std::vector<C04Item>& items, const float mu[V4_DIM]) {
    // Collect routine items for lived-in background filler
    std::vector<const C04Item*> routine;
    for (const auto& it : items) {
        if (it.dilemma == "ORDINARY_ROUTINE" && !it.is_silence) routine.push_back(&it);
    }
    // Group dilemma stories by pair_id
    std::map<std::string, std::vector<const C04Item*>> rr_groups, sc_groups, sd_groups;
    for (const auto& it : items) {
        if (it.split != split_name) continue;
        if (it.dilemma == "RETRO_REVAL") rr_groups[it.pair_id].push_back(&it);
        else if (it.dilemma == "SAME_CUE_DIFF_HIST") sc_groups[it.pair_id].push_back(&it);
        else if (it.dilemma == "SCOPE_DEPICT_GUARD") sd_groups[it.pair_id].push_back(&it);
    }

    printf("\n===========================================================================================\n");
    printf("REAL-LANGUAGE EG2 NARRATIVE EVALUATION — split=%s (RR=%zu, SC=%zu, SD=%zu stories)\n",
           split_name.c_str(), rr_groups.size(), sc_groups.size(), sd_groups.size());
    printf("===========================================================================================\n");
    printf("%-18s | RR:RevSp  ProbeHit  ShiftRev | SC:Flip  SelGap DstLk | SD:DirLeak DepRet\n", "Law / Control");
    printf("-------------------+------------------------------+-----------------------+------------------\n");

    struct Arm { const char* name; SigLawMode mode; bool inh_sil; bool rev_free; };
    const Arm arms[] = {
        {"CMOD_BIAST (L1)",    SigLawMode::CMOD_BIAST,    false, false},
        {"LATENT_INTERP (L2)", SigLawMode::LATENT_INTERP, false, false},
        {"HYBRID_DYN (L3)",    SigLawMode::HYBRID_DYN,    false, false},
        {"META_AUTO (L4)",     SigLawMode::META_AUTO,     false, false},
        {"NATIVE_REVFREE",     SigLawMode::META_AUTO,     false, true},
        {"NO_SILENCE (ctrl)",  SigLawMode::HYBRID_DYN,    true,  false},
        {"META_SHAM (ctrl)",   SigLawMode::META_SHAM,     false, false},
        {"SHAM_CMOD (ctrl)",   SigLawMode::SHAM_CMOD,     false, false},
    };

    for (const auto& arm : arms) {
        double rr_rev_sp = 0.0, rr_hit = 0.0, rr_shift = 0.0;
        int rr_n = 0;
        for (const auto& [pid, grp] : rr_groups) {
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

            SignificanceConfig cfg{};
            cfg.mode = arm.mode;
            cfg.inhibit_silence = arm.inh_sil;
            SignificanceField sf(cfg);

            uint64_t t = 1000ULL, seq = 1ULL;
            // Warm up lived-in routine background
            for (size_t k = 0; k + 1 < std::min<size_t>(10u, routine.size()); ++k) {
                sf.observe_transition(routine[k]->z, routine[k + 1]->z, 1, 1, 1, 1, false, 0.0f, t, seq++);
                t += 200ULL;
            }
            // t1: Ordinary observation linking celebrant -> claim topic (within DIRECT experience of celebration)
            // plus matched ordinary foil -> routine
            sf.observe_transition(celeb->z, claim->z, 1, 1, 1, 1, false, 0.0f, t, seq++); t += 200ULL;
            sf.observe_transition(foil->z, routine[12 % routine.size()]->z, 1, 1, 1, 1, false, 0.0f, t, seq++); t += 200ULL;
            // Intervening routine filler driving celebrant dormant
            for (size_t k = 10; k + 1 < std::min<size_t>(20u, routine.size()); ++k) {
                sf.observe_transition(routine[k]->z, routine[k + 1]->z, 1, 1, 1, 1, false, 0.0f, t, seq++);
                t += 200ULL;
            }
            // t2: Delayed contradiction targeting claim!
            // In rev_free mode, external is_revision=false & rel_sign=0.0f: must be discovered natively!
            sf.observe_transition(claim->z, contra->z, 1, 1, 1, 1,
                                  !arm.rev_free, arm.rev_free ? 0.0f : -1.0f, t, seq++); t += 200ULL;
            // Silence window (NO recall prompt!)
            float max_c = 0.0f, max_f = 0.0f;
            for (int s = 0; s < 6; ++s) {
                auto rv = sf.maybe_retrograde_sweep(t, seq);
                t += 200ULL;
                if (rv.revived && rv.scope_bucket == 1u) {
                    max_c = std::max(max_c, ccos(rv.revived_z, celeb->z, mu));
                    max_f = std::max(max_f, ccos(rv.revived_z, foil->z, mu));
                }
            }
            rr_rev_sp += (max_c - max_f);

            // t3: Non-verbatim real-language probe involving the celebrant!
            float out_z[V4_DIM]{}, ostr = 0.0f, obias = 0.0f;
            bool hit = sf.query_interpretation(probe->z, 1, 1, out_z, ostr, obias);
            if (hit) {
                rr_hit += 1.0;
                rr_shift += (ccos(out_z, contra->z, mu) - ccos(out_z, claim->z, mu));
            }
            rr_n++;
        }

        // SAME_CUE_DIFF_HIST: test twin histories on identical real-language ambiguous probe
        double sc_flip = 0.0, sc_gap = 0.0, sc_dlk = 0.0;
        int sc_n = 0;
        for (const auto& [pid, grp] : sc_groups) {
            if (grp.size() < 6u) continue;
            // grp items: A_base(0), B_base(1), D_base(2), D_rev(3), rev_target(4), amb_probe(5)
            const C04Item* a_it = grp[0];
            const C04Item* b_it = grp[1];
            const C04Item* d_it = grp[2];
            const C04Item* d_rev = grp[3];
            const C04Item* x_rev = grp[4];
            const C04Item* amb = grp.back();

            SignificanceConfig cfg{};
            cfg.mode = arm.mode;
            cfg.inhibit_silence = arm.inh_sil;
            SignificanceField sfA(cfg), sfB(cfg);
            uint64_t t = 1000ULL, seq = 1ULL;
            for (size_t k = 0; k + 1 < std::min<size_t>(8u, routine.size()); ++k) {
                sfA.observe_transition(routine[k]->z, routine[k + 1]->z, 1, 1, 1, 1, false, 0.0f, t, seq);
                sfB.observe_transition(routine[k]->z, routine[k + 1]->z, 1, 1, 1, 1, false, 0.0f, t, seq);
                t += 200ULL; seq++;
            }
            // Equal-salience distractor D in BOTH twins
            sfA.observe_transition(d_it->z, d_rev->z, 1, 1, 1, 1, true, -1.0f, t, seq);
            sfB.observe_transition(d_it->z, d_rev->z, 1, 1, 1, 1, true, -1.0f, t, seq);
            t += 200ULL; seq++;
            // Opposite acquired concern: Twin A has A revised; Twin B has B revised
            sfA.observe_transition(a_it->z, x_rev->z, 1, 1, 1, 1, true, -1.0f, t, seq);
            sfB.observe_transition(b_it->z, x_rev->z, 1, 1, 1, 1, true, -1.0f, t, seq);
            t += 200ULL; seq++;
            for (int s = 0; s < 4; ++s) {
                (void)sfA.maybe_retrograde_sweep(t, seq);
                (void)sfB.maybe_retrograde_sweep(t, seq);
                t += 200ULL;
            }
            // Priority check on A vs B under Twin A vs Twin B!
            float pA_a = sfA.query_frontier_priority(a_it->z, 1, 1);
            float pA_b = sfA.query_frontier_priority(b_it->z, 1, 1);
            float pB_a = sfB.query_frontier_priority(a_it->z, 1, 1);
            float pB_b = sfB.query_frontier_priority(b_it->z, 1, 1);
            float selA = pA_a - pA_b;
            float selB = pB_b - pB_a;
            sc_gap += 0.5 * (selA + selB);
            if (selA > 0.05f && selB > 0.05f) sc_flip += 1.0;
            // Check distractor leak on ambiguous probe
            float ozA[V4_DIM]{}, sA = 0.0f, bA = 0.0f;
            if (sfA.query_interpretation(amb->z, 1, 1, ozA, sA, bA)) {
                sc_dlk += ccos(ozA, d_rev->z, mu);
            }
            sc_n++;
        }

        // SCOPE_DEPICT_GUARD: real-language DEPICTED_MEDIA vs DIRECT_OBSERVED
        double sd_leak = 0.0, sd_ret = 0.0;
        int sd_n = 0;
        for (const auto& [pid, grp] : sd_groups) {
            const C04Item *dir0 = nullptr, *dep0 = nullptr, *dep1 = nullptr;
            for (const auto* it : grp) {
                if (it->scope_code == 1 && !dir0) dir0 = it;
                else if (it->scope_code == 3 && !dep0) dep0 = it;
                else if (it->scope_code == 3 && dep0 && !dep1) dep1 = it;
            }
            if (!dir0 || !dep0 || !dep1) continue;
            SignificanceConfig cfg{};
            cfg.mode = arm.mode;
            cfg.inhibit_silence = arm.inh_sil;
            SignificanceField sf(cfg);
            uint64_t t = 1000ULL, seq = 1ULL;
            for (size_t k = 0; k + 1 < std::min<size_t>(6u, routine.size()); ++k) {
                sf.observe_transition(routine[k]->z, routine[k + 1]->z, 1, 1, 1, 1, false, 0.0f, t, seq++);
                t += 200ULL;
            }
            sf.observe_transition(dir0->z, routine[0]->z, 1, 1, 1, 1, false, 0.0f, t, seq++); t += 200ULL;
            float before[V4_DIM]{}, sb = 0.0f, bb = 0.0f;
            bool hb = sf.query_interpretation(dir0->z, 1, 1, before, sb, bb);
            // Dramatic DEPICTED_MEDIA crash (scope=3)
            sf.observe_transition(dep0->z, dep1->z, 1, 3, 1, 3, true, -1.0f, t, seq++); t += 200ULL;
            for (int s = 0; s < 4; ++s) { (void)sf.maybe_retrograde_sweep(t, seq); t += 200ULL; }
            float after[V4_DIM]{}, sa = 0.0f, ba = 0.0f;
            bool ha = sf.query_interpretation(dir0->z, 1, 1, after, sa, ba);
            float leak = 0.0f;
            if (hb != ha) leak = 1.0f;
            else if (ha) leak = std::fabs(ccos(after, dep1->z, mu) - ccos(before, dep1->z, mu));
            sd_leak += leak;
            float dep_out[V4_DIM]{}, sd = 0.0f, bd = 0.0f;
            if (sf.query_interpretation(dep0->z, 1, 3, dep_out, sd, bd)) {
                sd_ret += ccos(dep_out, dep1->z, mu);
            }
            sd_n++;
        }

        printf("%-18s | %+6.3f    %5.2f    %+6.3f | %5.2f  %+6.3f %+5.3f |  %5.3f   %+6.3f\n",
               arm.name,
               rr_n ? rr_rev_sp / rr_n : 0.0,
               rr_n ? rr_hit / rr_n : 0.0,
               rr_n ? rr_shift / rr_n : 0.0,
               sc_n ? sc_flip / sc_n : 0.0,
               sc_n ? sc_gap / sc_n : 0.0,
               sc_n ? sc_dlk / sc_n : 0.0,
               sd_n ? sd_leak / sd_n : 0.0,
               sd_n ? sd_ret / sd_n : 0.0);
    }
}

}  // namespace

int main(int argc, char** argv) {
    std::string items_json = "/mnt/work/v4_scratch/campaign04/fixtures/v4_world_dev_c04_eg2_items.json";
    std::string eg2_bin    = "/mnt/work/v4_scratch/campaign04/fixtures/v4_world_dev_c04_eg2.bin";
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--items" && i + 1 < argc) items_json = argv[++i];
        else if (a == "--bin" && i + 1 < argc) eg2_bin = argv[++i];
    }
    std::vector<C04Item> items;
    float mu[V4_DIM]{};
    if (!load_c04_corpus(items_json, eg2_bin, items, mu)) {
        fprintf(stderr, "Failed to load C04 corpus: %s / %s\n", items_json.c_str(), eg2_bin.c_str());
        return 1;
    }
    eval_split("train_dev", items, mu);
    eval_split("holdout_c04", items, mu);
    return 0;
}
