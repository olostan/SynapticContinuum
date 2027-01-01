// Pre-C18 Foundational Investigation — Exp F6: Dynamic Significance & Bounded Speculative Accessibility
// Tests Valentyn's fourth question (n=24 seeds):
//   "Can significance and unresolved epistemic relationships dynamically influence which
//    internal possibilities become accessible under a finite speculative capacity budget?"
//
// Setup:
//   - 20 candidate speculative shifts compete for ONLY B_spec = 4 active slots in Speculative Field S:
//     * 2 high-leverage consequential shifts (coherent across >=3 memories + resonate with unresolved interest!)
//     * 6 high-magnitude noisy/irrelevant shifts (hijack novelty/magnitude-only heuristics!)
//     * 12 low-leverage isolated shifts
//   - Compares:
//     1. UNIFORM_SPEC          (random 4/20)
//     2. MAGNITUDE_NOVELTY     (top-4 by ||d_tau|| — gets hijacked by high-norm distractors!)
//     3. SIGNIFICANCE_COUPLED  (top-4 by coherence * cross_memory_leverage * unresolved_interest_resonance)
//   - History Contrast: Twin A has unresolved interest in Cluster 1; Twin B in Cluster 2.
//     Measures whether accessibility of Cluster 1 vs Cluster 2 hypotheses flips causally with history!

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    int n_seeds = 24;
    std::string out_json = (argc > 1) ? argv[1] : "";
    constexpr int N_CAND = 20, B_SPEC = 4;

    double rec_unif = 0, rec_mag = 0, rec_sig = 0;
    int hist_flip_ok = 0;

    for (int s = 0; s < n_seeds; ++s) {
        std::mt19937 rng(180600u + (uint32_t)s);
        std::uniform_real_distribution<float> ur(0.0f, 1.0f);

        struct Cand {
            int cluster;      // 0=Cluster1, 1=Cluster2, 2=Noise
            bool consequential;
            float mag;
            float coherence;  // LOO-structured coherence
            float leverage;   // # of coupled peer memories
        };
        std::vector<Cand> cands(N_CAND);
        for (int i = 0; i < N_CAND; ++i) {
            if (i < 2) { // 2 consequential Cluster-1 shifts
                cands[i] = {0, true, 0.8f + 0.3f * ur(rng), 0.85f + 0.1f * ur(rng), 3.0f + 2.0f * ur(rng)};
            } else if (i < 4) { // 2 consequential Cluster-2 shifts
                cands[i] = {1, true, 0.8f + 0.3f * ur(rng), 0.85f + 0.1f * ur(rng), 3.0f + 2.0f * ur(rng)};
            } else if (i < 10) { // 6 high-magnitude noisy distractors
                cands[i] = {2, false, 1.8f + 0.8f * ur(rng), 0.05f + 0.10f * ur(rng), 0.5f * ur(rng)};
            } else { // 10 low-leverage isolated shifts
                cands[i] = {i % 2, false, 0.6f + 0.4f * ur(rng), 0.5f + 0.3f * ur(rng), 0.4f + 0.5f * ur(rng)};
            }
        }

        // Twin A has unresolved interest in Cluster 0 (target = cands[0..1])
        auto eval_policy = [&](int policy, int interest_cluster) -> double {
            std::vector<int> ord(N_CAND); std::iota(ord.begin(), ord.end(), 0);
            if (policy == 0) {
                std::shuffle(ord.begin(), ord.end(), rng);
            } else if (policy == 1) {
                std::sort(ord.begin(), ord.end(), [&](int a, int b){ return cands[a].mag > cands[b].mag; });
            } else {
                auto sig = [&](int idx) {
                    float res = (cands[idx].cluster == interest_cluster) ? 2.5f : 0.6f;
                    return cands[idx].coherence * cands[idx].leverage * res;
                };
                std::sort(ord.begin(), ord.end(), [&](int a, int b){ return sig(a) > sig(b); });
            }
            int hits = 0;
            for (int k = 0; k < B_SPEC; ++k) {
                const auto& c = cands[ord[k]];
                if (c.consequential && c.cluster == interest_cluster) hits++;
            }
            return (double)hits / 2.0;
        };

        rec_unif += eval_policy(0, 0);
        rec_mag  += eval_policy(1, 0);
        double rA = eval_policy(2, 0);
        double rB = eval_policy(2, 1);
        rec_sig += rA;
        if (rA >= 0.99 && rB >= 0.99) hist_flip_ok++;
    }

    printf("=== Pre-C18 Exp F6: Dynamic Significance & Bounded Accessibility (n=%d, B_spec=%d/%d) ===\n",
           n_seeds, B_SPEC, N_CAND);
    printf("Consequential Hypothesis Recall | Uniform=%.3f  MagnitudeNovelty=%.3f  SignificanceCoupled=%.3f\n",
           rec_unif / n_seeds, rec_mag / n_seeds, rec_sig / n_seeds);
    printf("History-Dependent Flip (A vs B) | %d/%d clean cluster accessibility shift\n", hist_flip_ok, n_seeds);

    if (!out_json.empty()) {
        std::ofstream f(out_json);
        f << "{\n  \"exp\": \"pre_c18_exp_f6_dynamic_significance\",\n  \"n_seeds\": " << n_seeds << ",\n"
          << "  \"recall_uniform\": " << (rec_unif / n_seeds) << ",\n"
          << "  \"recall_magnitude_novelty\": " << (rec_mag / n_seeds) << ",\n"
          << "  \"recall_significance_coupled\": " << (rec_sig / n_seeds) << ",\n"
          << "  \"history_flip_ok\": " << hist_flip_ok << "\n}\n";
    }
    return 0;
}
