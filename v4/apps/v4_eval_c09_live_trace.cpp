// SynapticContinuum V4 — Campaign 09 Human-Readable Live Trace Inspector (V4SF v12)
// Feeds the clean 165-item real multi-story corpus into live SignificanceField (V4SF v12),
// runs genuine zero-input silence, and prints human-readable vignettes of:
//   1. Acquired Bilinear Domain-Coupled Operators (v_m -> u_m, sigma, mp_ratio, is_observed=0)
//   2. Strongest Gauge-Invariant Commutator Links J[m,n] = <v_n, u_m>
//   3. Active Functional Geometry foreground hits & surgical ablation impact!

#include "../runtime/significance_field.hpp"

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

bool load_mv_bin(const std::string& path, uint32_t& out_n, std::vector<float>& out_v) {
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

std::vector<ItemMeta> load_meta(const std::string& path) {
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
    if (!load_mv_bin(bin_path, n, vecs)) return 1;
    auto meta = load_meta(js_path);
    if (meta.size() != n) return 1;

    SignificanceConfig scfg{};
    scfg.mode = SigLawMode::META_AUTO;
    scfg.disp_law = DispositionLaw::MULTISCALE_FULL;
    scfg.c07_recon_law = ReconLaw::EXPLANATORY;
    scfg.c07_phase_ctc = true;
    scfg.c07_adj_rel = true;
    scfg.c08_self_dev = true;
    scfg.c08_calibrated_recon = true;
    scfg.c09_func_geom = true;
    SignificanceField sf(scfg);

    uint64_t t_ms = 1000ULL;
    for (uint32_t i = 0; i < n; ++i) {
        const float* zp = (i > 0u) ? (vecs.data() + (i - 1u) * 256u) : (vecs.data() + i * 256u);
        sf.observe_transition(zp, vecs.data() + i * 256u, 1u, 1u, 1u, 1u, false, 0.0f, t_ms, static_cast<uint64_t>(i + 1u));
        t_ms += 400ULL;
    }
    for (int sw = 0; sw < 400; ++sw) {
        t_ms += 250ULL;
        (void)sf.maybe_retrograde_sweep(t_ms, static_cast<uint64_t>(n));
    }

    auto st = sf.stats();
    SignificanceField::BankBilinDiag bd{};
    sf.inspect_bank_bilinear(1u, 1u, bd);

    auto txt = [&](uint64_t seq) -> std::string {
        if (seq == 0ULL || seq > n) return "<none>";
        const auto& m = meta[seq - 1u];
        return "[" + m.episode_id + " #" + std::to_string(seq) + "] " + m.text.substr(0, 68);
    };

    std::printf("=== C09 Live V4SF v12 Trace (165-item Multi-Story + 400 Silence Sweeps) ===\n");
    std::printf("  bilin_ops=%u phi_dim=%u comm_links=%llu maxJ=%.3f slots=%u xwakes=%llu merges=%llu lawTV=%.3f\n\n",
                st.c09_bilin_ops, st.c09_phi_dim,
                (unsigned long long)st.c09_comm_links, st.c09_max_comm_j,
                st.c08_durable_slots, (unsigned long long)st.c08_cross_region_wakes,
                (unsigned long long)st.c09_region_merges, st.c08_region_law_tv);

    std::printf("--- Acquired Bilinear Domain-Coupled Operators (v_m -> u_m, is_observed=0) ---\n");
    for (uint32_t m = 0; m < bd.n_bilin_ops; ++m) {
        const auto& op = bd.ops[m];
        std::printf("  BilinOp #%u (id=%llu, sigma=%.4f, mp=%.2fx, sup=%u, phi_w=%.2f, is_obs=%u):\n",
                    m, (unsigned long long)op.op_id, op.sigma, op.mp_ratio, op.support_count, op.phi_w, op.is_observed);
        std::printf("    A: %s  --->  %s\n", txt(op.top_src_seq_a).c_str(), txt(op.top_dst_seq_a).c_str());
        std::printf("    B: %s  --->  %s\n", txt(op.top_src_seq_b).c_str(), txt(op.top_dst_seq_b).c_str());
    }

    std::printf("\n--- Operator-Affordance Commutator Matrix J[m,n] = <v_n, u_m> ---\n");
    for (uint32_t m = 0; m < bd.n_bilin_ops; ++m) {
        std::printf("  m=%u:", m);
        for (uint32_t k = 0; k < bd.n_bilin_ops; ++k) {
            std::printf(" %+.3f", bd.comm_J[m * 8u + k]);
        }
        std::printf("\n");
    }
    return 0;
}
