// SynapticContinuum V4 — Campaign 04 PI-Refinement Audit Tool:
//   1. Learned MetaLawRouter context-sensitivity audit (5-regime routing matrix & mean pairwise TV)
//      on actual saved schema=9 checkpoints.
//   2. Native revision-free conflict precision / recall / false-positive audit on real-language train_dev.
//   3. Heterogeneous operator CPU execution-cost microbenchmark (us/call across modes & reservoir depths).

#include "../common/v4_math_hd.hpp"
#include "../runtime/checkpoint_store.hpp"
#include "../runtime/significance_field.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

using namespace v4;

namespace {

struct Item {
    int id = 0;
    std::string split;
    std::string dilemma;
    int is_revision = 0;
    int is_silence = 0;
    int scope_code = 1;
    float z[V4_DIM]{};
};

bool load_items(const std::string& json_path, const std::string& bin_path, std::vector<Item>& out) {
    std::ifstream jf(json_path);
    if (!jf) return false;
    std::string s((std::istreambuf_iterator<char>(jf)), std::istreambuf_iterator<char>());
    auto get_str = [&](const std::string& blk, const char* key) -> std::string {
        std::string pat = std::string("\"") + key + "\"";
        size_t p = blk.find(pat);
        if (p == std::string::npos) return "";
        size_t c = blk.find(':', p + pat.size());
        size_t q1 = blk.find('"', c + 1);
        size_t q2 = blk.find('"', q1 + 1);
        return (q1 != std::string::npos && q2 != std::string::npos) ? blk.substr(q1 + 1, q2 - q1 - 1) : "";
    };
    auto get_int = [&](const std::string& blk, const char* key, int def = 0) -> int {
        std::string pat = std::string("\"") + key + "\"";
        size_t p = blk.find(pat);
        if (p == std::string::npos) return def;
        size_t c = blk.find(':', p + pat.size());
        size_t i = c + 1;
        while (i < blk.size() && (blk[i] == ' ' || blk[i] == '\t')) ++i;
        return std::atoi(blk.c_str() + i);
    };
    size_t pos = s.find("\"items\"");
    if (pos == std::string::npos) return false;
    pos = s.find('[', pos);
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
        Item it{};
        it.id = get_int(blk, "id", 0);
        it.split = get_str(blk, "split");
        it.dilemma = get_str(blk, "c04_dilemma");
        it.is_revision = get_int(blk, "is_revision", 0);
        it.is_silence = get_int(blk, "is_silence", 0);
        it.scope_code = get_int(blk, "scope_kind_code", 1);
        out.push_back(std::move(it));
        pos = cb + 1;
    }
    std::ifstream bf(bin_path, std::ios::binary);
    if (!bf) return false;
    uint32_t n = 0, src_dim = 0;
    bf.read(reinterpret_cast<char*>(&n), 4);
    bf.read(reinterpret_cast<char*>(&src_dim), 4);
    if (!bf || n != out.size() || src_dim < V4_DIM) return false;
    std::vector<float> raw(static_cast<size_t>(n) * src_dim);
    bf.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(raw.size() * sizeof(float)));
    for (uint32_t i = 0; i < n; ++i) {
        std::memcpy(out[i].z, raw.data() + static_cast<size_t>(i) * src_dim, sizeof(float) * V4_DIM);
        v4_normalize_safe(out[i].z, out[i].z, V4_DIM);
    }
    return true;
}

void audit_ckpt_router(const char* label, const std::string& ckpt_dir, uint8_t scope_kind) {
    CheckpointConfig ccfg{};
    ccfg.dir = ckpt_dir;
    CheckpointStore cs(ccfg);
    auto rr = cs.restore(0ULL);
    if (!rr.ok) {
        printf("[%s] Failed to load checkpoint %s: %s\n", label, ckpt_dir.c_str(), rr.error.c_str());
        return;
    }
    SignificanceConfig cfg{};
    cfg.mode = SigLawMode::META_AUTO;
    SignificanceField sf(cfg);
    if (!sf.deserialize(rr.payload.significance_field_state.data(), rr.payload.significance_field_state.size())) {
        printf("[%s] Failed to deserialize SignificanceField blob (%zu B)\n",
               label, rr.payload.significance_field_state.size());
        return;
    }
    float w[5][kSigMetaOps]{};
    float mean_tv = 0.0f;
    if (!sf.query_meta_regime_profile(1u, scope_kind, w, mean_tv)) {
        printf("[%s] Bank not found for scope_kind=%u\n", label, scope_kind);
        return;
    }
    const char* rnames[5] = {"QUIET_HAB     ", "ROUTINE_FAM   ", "ACTIVE_CONCERN", "HIGH_NOVELTY  ", "HIGH_AMBIG    "};
    printf("\n=== Router Context-Sensitivity Audit: %s (mean pairwise TV = %.4f) ===\n", label, mean_tv);
    printf("Regime          | INERT  ROUTINE  ASSOC  RETRO  LATENT  EXPLORE\n");
    printf("----------------+----------------------------------------------\n");
    for (int r = 0; r < 5; ++r) {
        printf("%s  | %.3f   %.3f   %.3f  %.3f   %.3f    %.3f\n",
               rnames[r], w[r][0], w[r][1], w[r][2], w[r][3], w[r][4], w[r][5]);
    }
}

}  // namespace

int main(int argc, char** argv) {
    const std::string json_path = (argc > 1) ? argv[1]
        : "/mnt/work/v4_scratch/campaign04/fixtures/v4_world_dev_c04_eg2_items.json";
    const std::string bin_path = (argc > 2) ? argv[2]
        : "/mnt/work/v4_scratch/campaign04/fixtures/v4_world_dev_c04_eg2.bin";

    // 1. Audit learned MetaLawRouter context-sensitivity on saved checkpoints
    if (argc > 3) {
        for (int i = 3; i + 2 < argc; i += 3) {
            audit_ckpt_router(argv[i], argv[i + 1], static_cast<uint8_t>(std::atoi(argv[i + 2])));
        }
    }

    // 2. Native revision-free conflict precision / recall audit on real train_dev
    std::vector<Item> items;
    if (!load_items(json_path, bin_path, items)) {
        printf("Failed to load corpus.\n");
        return 1;
    }
    std::vector<const Item*> td;
    for (const auto& it : items) {
        if (it.split == "train_dev" && !it.is_silence) td.push_back(&it);
    }

    SignificanceConfig cfg{};
    cfg.mode = SigLawMode::META_AUTO;
    cfg.enable_native_conflict = true;
    SignificanceField sf(cfg);

    int tp = 0, fp = 0, fn = 0, tn = 0;
    int fp_routine = 0, fp_other_dilemma = 0;
    uint64_t t = 1000ULL, seq = 1ULL;
    for (size_t i = 1; i < td.size(); ++i) {
        const uint64_t before = sf.stats().native_conflicts;
        // Pass is_revision=false (zero external revision metadata!)
        (void)sf.observe_transition(td[i - 1]->z, td[i]->z, 1u, 1u, 1u, 1u, false, 0.0f, t, seq++);
        t += 250ULL;
        const bool fired = (sf.stats().native_conflicts > before);
        const bool truth_rev = (td[i]->is_revision != 0);
        if (fired && truth_rev) ++tp;
        else if (fired && !truth_rev) {
            ++fp;
            if (td[i]->dilemma == "ORDINARY_ROUTINE") ++fp_routine;
            else ++fp_other_dilemma;
        } else if (!fired && truth_rev) ++fn;
        else ++tn;
    }
    const double prec = (tp + fp > 0) ? static_cast<double>(tp) / (tp + fp) : 0.0;
    const double rec  = (tp + fn > 0) ? static_cast<double>(tp) / (tp + fn) : 0.0;
    printf("\n=== Native Revision-Free Conflict Audit (real train_dev, n=%zu transitions, 0 ext rev flags) ===\n",
           td.size() - 1);
    printf("Fired=%d | TP(true is_revision)=%d, FP=%d (ordinary_routine=%d, other_dilemma=%d), FN=%d, TN=%d\n",
           tp + fp, tp, fp, fp_routine, fp_other_dilemma, fn, tn);
    printf("Precision=%.3f, Recall=%.3f, BaseRate(is_revision)=%.3f\n",
           prec, rec, static_cast<double>(tp + fn) / static_cast<double>(td.size() - 1));

    // 3. Heterogeneous execution cost microbenchmark (CPU us/call)
    printf("\n=== CPU Execution Cost Microbenchmark (populated deep reservoir=%u cues) ===\n",
           sf.stats().deep_reservoir_size);
    const int N_BENCH = 2000;
    float out_z[V4_DIM]{}, ostr = 0.0f, obias = 0.0f;
    struct BenchMode { const char* name; SigLawMode mode; bool deep; };
    const BenchMode bms[] = {
        {"CMOD_BIAST (hot-64)",     SigLawMode::CMOD_BIAST,    false},
        {"LATENT_INTERP (hot-64)",  SigLawMode::LATENT_INTERP, false},
        {"HYBRID_DYN (hot-64)",     SigLawMode::HYBRID_DYN,    false},
        {"META_AUTO (hot-64)",      SigLawMode::META_AUTO,     false},
        {"META_AUTO (hot+deep)",    SigLawMode::META_AUTO,     true},
    };
    for (const auto& bm : bms) {
        SignificanceConfig bcfg{};
        bcfg.mode = bm.mode;
        bcfg.enable_deep_reservoir = bm.deep;
        SignificanceField bsf(bcfg);
        uint64_t bt = 1000ULL, bseq = 1ULL;
        for (size_t i = 1; i < td.size(); ++i) {
            (void)bsf.observe_transition(td[i - 1]->z, td[i]->z, 1u, 1u, 1u, 1u,
                                         td[i]->is_revision != 0, td[i]->is_revision ? -1.0f : 0.0f, bt, bseq++);
            bt += 250ULL;
        }
        auto t0 = std::chrono::steady_clock::now();
        int hits = 0;
        for (int k = 0; k < N_BENCH; ++k) {
            if (bsf.query_interpretation(td[static_cast<size_t>(k) % td.size()]->z, 1u, 1u, out_z, ostr, obias)) ++hits;
        }
        auto t1 = std::chrono::steady_clock::now();
        const double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / static_cast<double>(N_BENCH);
        printf("  %-24s : %7.2f us/query (hits=%d/%d, deep_res=%u)\n",
               bm.name, us, hits, N_BENCH, bsf.stats().deep_reservoir_size);
    }
    return 0;
}
