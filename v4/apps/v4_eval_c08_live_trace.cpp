// SynapticContinuum V4 — Campaign 08 Human-Readable Live Trace Inspector
// Feeds the clean 165-item real multi-story corpus (StoryWorld C06 + Riverbend Almanac, 0 placeholders)
// directly into live SignificanceField (V4SF v8 + V4RI v3), then runs genuine zero-input silence
// and prints exact human-readable story vignettes of:
//   1. Temporally oriented operators extracted during silence (with top supporting real transitions)
//   2. Remote assembly awakenings (low raw cosine -> high subspace-weighted operator collision!)
//   3. Endogenous operator-proposed hypotheses & calibrated reconsideration outcomes
//   4. Earned quiet verification (op_quiet == 1, op_quiet_skips > 0)

#include "../runtime/significance_field.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

using namespace v4;

namespace {

struct ItemMeta {
    int id = 0;
    std::string episode_id;
    std::string source_corpus;
    std::string text;
};

static bool load_mv_bin(const std::string& path, uint32_t& out_n, std::vector<float>& out_v) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    uint32_t d = 0;
    f.read(reinterpret_cast<char*>(&out_n), 4);
    f.read(reinterpret_cast<char*>(&d), 4);
    if (!f || d != 256u) return false;
    out_v.resize(static_cast<size_t>(out_n) * d);
    f.read(reinterpret_cast<char*>(out_v.data()), static_cast<std::streamsize>(out_v.size() * 4));
    return !!f;
}

static std::vector<ItemMeta> load_meta(const std::string& path) {
    std::ifstream f(path);
    std::string s((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    std::vector<ItemMeta> out;
    size_t pos = 0;
    while (true) {
        size_t p_id = s.find("\"id\":", pos);
        if (p_id == std::string::npos) break;
        size_t p_end = s.find('}', p_id);
        if (p_end == std::string::npos) break;
        std::string blk = s.substr(p_id, p_end - p_id);
        ItemMeta m{};
        m.id = std::atoi(blk.c_str() + 5);
        auto get_str = [&](const char* k) -> std::string {
            size_t pk = blk.find(k);
            if (pk == std::string::npos) return "";
            size_t q1 = blk.find('"', pk + std::strlen(k));
            if (q1 == std::string::npos) return "";
            size_t q2 = q1 + 1;
            while (q2 < blk.size() && !(blk[q2] == '"' && blk[q2 - 1] != '\\')) ++q2;
            return blk.substr(q1 + 1, q2 - q1 - 1);
        };
        m.episode_id = get_str("\"episode_id\":");
        m.source_corpus = get_str("\"source_corpus\":");
        m.text = get_str("\"text\":");
        out.push_back(m);
        pos = p_end + 1;
    }
    return out;
}

}  // namespace

int main() {
    uint32_t n = 0;
    std::vector<float> vecs;
    const std::string bin_path = "/mnt/work/v4_scratch/campaign08/corpus/c08_clean_multistory_mv.bin";
    const std::string js_path  = "/mnt/work/v4_scratch/campaign08/corpus/c08_clean_multistory_items.json";
    if (!load_mv_bin(bin_path, n, vecs)) {
        std::printf("[ERR] Failed to load %s\n", bin_path.c_str());
        return 1;
    }
    auto meta = load_meta(js_path);
    if (meta.size() != n) {
        std::printf("[ERR] Meta size %zu != bin count %u\n", meta.size(), n);
        return 1;
    }

    SignificanceConfig scfg{};
    scfg.mode = SigLawMode::META_AUTO;
    scfg.disp_law = DispositionLaw::MULTISCALE_FULL;
    scfg.c07_recon_law = ReconLaw::EXPLANATORY;
    scfg.c07_phase_ctc = true;
    scfg.c07_adj_rel = true;
    scfg.c08_self_dev = true;
    scfg.c08_calibrated_recon = true;
    SignificanceField sf(scfg);

    std::printf("=== C08 Live SignificanceField Trace on Clean 165-Item Multi-Story Corpus ===\n");
    std::printf("Phase 1: Reading %u real non-silence observations (StoryWorld C06 + Riverbend)...\n", n);

    uint64_t t_ms = 1000ULL;
    for (uint32_t i = 0; i < n; ++i) {
        const float* z_prev = (i > 0u) ? (vecs.data() + (i - 1u) * 256u) : (vecs.data() + i * 256u);
        const float* z_curr = vecs.data() + i * 256u;
        sf.observe_transition(z_prev, z_curr, 1u, 1u, 1u, 1u, false, 0.0f, t_ms, static_cast<uint64_t>(i + 1u));
        t_ms += 400ULL;
    }
    auto st_read = sf.stats();
    std::printf("  End of reading (t=%llums): obs=%llu births=%llu wakes=%llu ops=%llu rem=%llu\n",
                static_cast<unsigned long long>(t_ms),
                static_cast<unsigned long long>(st_read.obs_writes),
                static_cast<unsigned long long>(st_read.c07_births),
                static_cast<unsigned long long>(st_read.c07_wakes),
                static_cast<unsigned long long>(st_read.c08_ops_extracted),
                static_cast<unsigned long long>(st_read.c08_remote_awakenings));

    std::printf("\nPhase 2: Genuine Zero-Input Silence (200 sweeps, ZERO external input!)...\n");
    for (int sw = 0; sw < 200; ++sw) {
        t_ms += 250ULL;
        (void)sf.maybe_retrograde_sweep(t_ms, static_cast<uint64_t>(n));
    }

    auto st_sil = sf.stats();
    SignificanceField::BankOperatorDiag od{};
    sf.inspect_bank_operators(1u, 1u, od);

    std::printf("  End of silence (t=%llums): sensory_ema=%.4f op_quiet=%u\n",
                static_cast<unsigned long long>(t_ms), od.sensory_drive_ema, od.op_quiet);
    std::printf("  Counters: ops=%llu rem_awaken=%llu op_hyp=%llu op_win=%llu op_qsk=%llu | "
                "swp=%llu set=%llu dis=%llu flp=%llu silC=%llu\n\n",
                static_cast<unsigned long long>(st_sil.c08_ops_extracted),
                static_cast<unsigned long long>(st_sil.c08_remote_awakenings),
                static_cast<unsigned long long>(st_sil.c08_op_hyp_proposals),
                static_cast<unsigned long long>(st_sil.c08_op_hyp_wins),
                static_cast<unsigned long long>(st_sil.c08_op_quiet_skips),
                static_cast<unsigned long long>(st_sil.c07_recon_sweeps),
                static_cast<unsigned long long>(st_sil.c07_settled),
                static_cast<unsigned long long>(st_sil.c07_disengaged),
                static_cast<unsigned long long>(st_sil.c07_stance_flips),
                static_cast<unsigned long long>(st_sil.endo_silence_cascades));

    auto txt = [&](uint64_t seq) -> std::string {
        if (seq == 0ULL || seq > n) return "<none>";
        const auto& m = meta[seq - 1u];
        return "[" + m.episode_id + " #" + std::to_string(seq) + "] " + m.text.substr(0, 72);
    };

    std::printf("--- Extracted Temporal Operators (%u active, is_observed=0) ---\n", od.n_ops);
    for (uint32_t m = 0; m < od.n_ops; ++m) {
        const auto& op = od.ops[m];
        std::printf("  Op #%llu (LOO_coh=%.3f, support=%u, is_obs=%u):\n",
                    static_cast<unsigned long long>(op.op_id), op.loo_coh, op.support_count, op.is_observed);
        std::printf("    A: %s  --->  %s\n", txt(op.top_src_seq_a).c_str(), txt(op.top_dst_seq_a).c_str());
        std::printf("    B: %s  --->  %s\n", txt(op.top_src_seq_b).c_str(), txt(op.top_dst_seq_b).c_str());
    }

    std::printf("\n--- Remote Assembly Awakenings (%u recorded during silence) ---\n", od.n_remote_traces);
    for (uint32_t t = 0; t < od.n_remote_traces; ++t) {
        const auto& tr = od.traces[t];
        std::printf("  [t=%llums Op #%llu] raw_cos=%.3f -> sub_cos=%.3f:\n",
                    static_cast<unsigned long long>(tr.lifetime_ms),
                    static_cast<unsigned long long>(tr.op_id), tr.raw_cos, tr.sub_cos);
        std::printf("    FROM: %s\n", txt(tr.seq_from).c_str());
        std::printf("    TO:   %s\n", txt(tr.seq_to).c_str());
    }
    return 0;
}
